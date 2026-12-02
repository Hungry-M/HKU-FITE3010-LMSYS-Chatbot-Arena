"""Export the pinned Bonsai PyTorch preference adapter to Prism's native tensor layout."""

import hashlib
import json
from pathlib import Path
import struct

import gguf
import numpy as np
import torch


MLP = {"gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}
ATTN = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output"}
GDN = {"in_proj_qkv": "attn_qkv", "out_proj": "ssm_out"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def v_permutations(config):
    keys, values = (config[name] for name in ("linear_num_key_heads", "linear_num_value_heads"))
    kv, vv = (config[name] for name in ("linear_key_head_dim", "linear_value_head_dim"))
    heads = np.arange(values).reshape(values // keys, keys).T.flatten()
    value = (heads[:, None] * vv + np.arange(vv)).flatten()
    qk = 2 * keys * kv
    qkv = np.concatenate((np.arange(qk), qk + value))
    return np.argsort(value), np.argsort(qkv)


def export_adapter(base, checkpoint, config_path, lock, output):
    config = json.loads(config_path.read_bytes())["text_config"]
    if digest(checkpoint) != lock["mounted"]["adapter.pt"]:
        raise ValueError("Frozen LoRA and classification head digest mismatch")
    source = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    reader = gguf.GGUFReader(base)
    if (reader.fields["general.architecture"].contents(), reader.fields["prism.hadamard.gdn_v_grouped"].contents()) != (
        "qwen35", True
    ):
        raise ValueError("Expected qwen35 with Prism's grouped GDN layout")
    shapes = {tensor.name: tuple(tensor.shape) for tensor in reader.tensors}
    metadata = {tensor.name: int(tensor.tensor_type) for tensor in reader.tensors}
    expected_type = gguf.GGMLQuantizationType.PQ2_0 if "-PQ2_0.gguf" in base.name else gguf.GGMLQuantizationType.PTQ1_0
    inverse_v, inverse_qkv = v_permutations(config)
    adapter_path = output / "bonsai-r16.gguf"
    writer = gguf.GGUFWriter(adapter_path, "qwen35")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 32.)
    used = {"head.weight", "head.bias"}
    projections = 0
    for layer, layer_type in enumerate(config["layer_types"]):
        stem = f"text.layers.{layer}"
        native = f"blk.{layer}"
        family = ("self_attn", ATTN) if layer_type == "full_attention" else ("linear_attn", GDN)
        for scope, mapping in (("mlp", MLP), family):
            for projection, target in mapping.items():
                source_key = f"{stem}.{scope}.{projection}"
                a_key, b_key = (f"{source_key}.{key}.weight" for key in ("lora_a", "lora_b"))
                a, b = (source[key].float().numpy() for key in (a_key, b_key))
                target = f"{native}.{target}.weight"
                width, count = shapes[target]
                if metadata[target] != expected_type or a.shape != (16, width) or b.shape != (count, 16):
                    raise ValueError(f"Unexpected adapter or {expected_type.name} shape for {target}")
                # The trained PyTorch adapter uses HF order. Prism's QKV emits the pre-permutation
                # rows, and the raw input to its SSM out LoRA precedes the grouped Hadamard path.
                if scope == "linear_attn" and projection == "in_proj_qkv":
                    b = b[inverse_qkv]
                if scope == "linear_attn" and projection == "out_proj":
                    a = a[:, inverse_v]
                writer.add_tensor(target + ".lora_a", np.ascontiguousarray(a))
                writer.add_tensor(target + ".lora_b", np.ascontiguousarray(b))
                used.update((a_key, b_key))
                projections += 1
    if set(source) != used or projections != 352:
        raise ValueError(f"Partial export, {projections} projections and {len(set(source) - used)} unmatched tensors")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    head, bias = (source[key].float().numpy() for key in ("head.weight", "head.bias"))
    width = config["hidden_size"]
    if head.shape != (3, width) or bias.shape != (3,):
        raise ValueError("Unexpected classification head shape")
    head_path = output / "classification-head.bin"
    with head_path.open("wb") as handle:
        handle.write(struct.pack("<I", width))
        handle.write(head.astype("<f4", copy=False).tobytes())
        handle.write(bias.astype("<f4", copy=False).tobytes())
    receipt = {"adapter_sha256": digest(adapter_path), "head_sha256": digest(head_path), "projections": projections,
               "rank": 16, "alpha": 32, "source_adapter_sha256": lock["mounted"]["adapter.pt"],
               "classes": ["A", "B", "tie"]}
    (output / "native-adapter.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return adapter_path, head_path
