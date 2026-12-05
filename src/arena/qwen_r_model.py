"""Load the released Qwen R sequence classifier and run probability inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MODEL_ID = "empero-ai/Qwen3.8-9B-Distill"
MODEL_REVISION = "0934f3d2327ff2df2197495278c4c46ae5a56bd9"
SNAPSHOT_SHA256 = {
    "model.safetensors": "90d46f174c3cfc0d29a782f49402d7474f46c035df29afd0c815240427f6f062",
    "config.json": "6402b8267f5d05f0e84b41d83435699627cac618a67e30d7edf09de9161fae5f",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
}
ADAPTER_SHA256 = "4acfef26afeb0007521b6c834b4dca27b4df6347a69fceca048c34132d93d264"
RELEASE_F0_LOG_LOSS = 0.8908002266535753


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_adapter(directory: Path) -> dict[str, str]:
    config_path = directory / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (config.get("base_model_name_or_path") != MODEL_ID or config.get("revision") != MODEL_REVISION
            or config.get("modules_to_save") != ["score"] or config.get("r") != 16):
        raise ValueError("Adapter configuration does not match the released Qwen R classifier")
    weights = sha256(directory / "adapter_model.safetensors")
    if weights != ADAPTER_SHA256:
        raise ValueError("Adapter weights do not match the released Qwen R SHA-256")
    return {"weights_sha256": weights, "config_sha256": sha256(config_path)}


def verify_snapshot(directory: Path) -> None:
    for name, expected in SNAPSHOT_SHA256.items():
        path = directory / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Unexpected or incomplete pinned Qwen snapshot file: {path}")


def load_qwen_r(adapter: Path, snapshot: Path | None):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors import safe_open
    from torch import nn
    from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig, Qwen3_5TextModel

    class TextPreferenceClassifier(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            self.config = backbone.config
            self.name_or_path = backbone.name_or_path
            self.is_loaded_in_4bit = True
            self.score = nn.Linear(4096, 3, device=backbone.embed_tokens.weight.device, dtype=torch.float32)

        def forward(self, input_ids, attention_mask):
            hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                                   use_cache=False).last_hidden_state
            last = attention_mask.sum(dim=1) - 1
            pooled = hidden[torch.arange(len(last), device=last.device), last]
            return self.score(pooled.float())

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen R inference requires an available CUDA GPU")
    source = str(snapshot) if snapshot else MODEL_ID
    pinned = {"local_files_only": True} if snapshot else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **pinned)
    config = AutoConfig.from_pretrained(source, **pinned).get_text_config()
    if config.hidden_size != 4096:
        raise ValueError("Qwen R expects a text backbone with a 4096-dimensional hidden state")
    backbone, info = Qwen3_5TextModel.from_pretrained(
        source, config=config, key_mapping={r"^model\.language_model\.": ""},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        ),
        device_map={"": 0}, dtype=torch.float16, attn_implementation="sdpa",
        output_loading_info=True, use_safetensors=True, **pinned,
    )
    for field in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors"):
        if info.get(field):
            raise RuntimeError(f"Incomplete Qwen text checkpoint ({field}): {info[field]}")
    if any(key.startswith(("model.language_model.", "language_model.")) for key in info["unexpected_keys"]):
        raise RuntimeError("Some Qwen source text weights were unused")
    model = PeftModel.from_pretrained(
        TextPreferenceClassifier(backbone), adapter, is_trainable=False, autocast_adapter_dtype=False,
    ).requires_grad_(False).eval()
    restored = get_peft_model_state_dict(model)
    with safe_open(adapter / "adapter_model.safetensors", framework="pt", device="cpu") as weights:
        if set(restored) != set(weights.keys()):
            raise RuntimeError("Loaded LoRA and classification-head keys differ from the Release")
        for name, value in restored.items():
            expected = weights.get_tensor(name).to(value.dtype)
            if not torch.equal(value.detach().cpu(), expected):
                raise RuntimeError(f"Released tensor did not load correctly: {name}")
    if model.base_model.model.score.modules_to_save["default"].weight.dtype != torch.float32:
        raise RuntimeError("Qwen R classification head must remain FP32")
    padding = tokenizer.pad_token_id
    if padding is None:
        raise RuntimeError("Pinned Qwen tokenizer has no padding token")

    def predict(batch: list[list[int]]) -> np.ndarray:
        width = max(map(len, batch))
        ids = torch.full((len(batch), width), padding, device="cuda:0", dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, tokens in enumerate(batch):
            ids[i, :len(tokens)] = torch.tensor(tokens, device=ids.device)
            mask[i, :len(tokens)] = 1
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=mask)
            return logits.softmax(dim=-1).cpu().numpy()

    return tokenizer, predict
