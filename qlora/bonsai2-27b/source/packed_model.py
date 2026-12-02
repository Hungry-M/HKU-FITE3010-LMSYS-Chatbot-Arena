"""Trainable text graph backed by the official Bonsai PTQ1_0 file."""

import json
import mmap
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from probe_ptq import Header, rotate


MODEL_SHA256 = "53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3"


@triton.jit
def expand_ptq(packed, rows, out, size: tl.constexpr, width: tl.constexpr, gather: tl.constexpr,
               tile: tl.constexpr):
    i = tl.program_id(0) * tile + tl.arange(0, tile)
    column = i % width
    row = i // width
    if gather:
        row = tl.load(rows + row, i < size, other=0).to(tl.int64)
    linear = row * width + column
    base = (linear // 128) * 28
    n = linear % 128
    # A group stores 16 lanes of 5 trits, 8 lanes of 5, then 2 lanes of 4.
    byte = tl.where(n < 80, n % 16, tl.where(n < 120, 16 + (n-80) % 8, 24 + (n-120) % 2))
    digit = tl.where(n < 80, n // 16, tl.where(n < 120, (n-80) // 8, (n-120) // 2))
    power = tl.where(digit == 0, 1, tl.where(digit == 1, 3, tl.where(digit == 2, 9,
                     tl.where(digit == 3, 27, 81))))
    encoded = tl.load(packed + base + byte, i < size, other=0).to(tl.int32)
    trit = (((encoded * power) & 255) * 3 >> 8) - 1
    low = tl.load(packed + base + 26, i < size, other=0).to(tl.uint16)
    high = tl.load(packed + base + 27, i < size, other=0).to(tl.uint16)
    scale = (low | (high << 8)).to(tl.uint16).to(tl.float16, bitcast=True)
    tl.store(out + i, trit.to(tl.float32) * scale.to(tl.float32), i < size)


def decode(raw, width, count, dtype, indices=None):
    if indices is not None:
        indices = indices.contiguous()
    decoded = torch.empty((count, width), dtype=dtype, device=raw.device)
    tile = 1024
    expand_ptq[(triton.cdiv(decoded.numel(), tile),)](
        raw, raw if indices is None else indices, decoded, decoded.numel(), width, indices is not None, tile)
    return decoded


def hadamard(x, matrix):
    return F.linear(x.reshape(-1, matrix.shape[0]), matrix).reshape_as(x)


class PackedMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, raw, shape, signs, had, dtype):
        ctx.save_for_backward(raw, signs, had)
        ctx.shape, ctx.dtype, ctx.x_dtype = shape, dtype, x.dtype
        transformed = hadamard((x * signs).to(dtype), had)
        return F.linear(transformed, decode(raw, *shape, dtype))

    @staticmethod
    def backward(ctx, grad):
        raw, signs, had = ctx.saved_tensors
        weight = decode(raw, *ctx.shape, ctx.dtype)
        rotated = F.linear(grad.to(ctx.dtype), weight.T)
        return (hadamard(rotated, had) * signs).to(ctx.x_dtype), None, None, None, None, None


class Projection(nn.Module):
    def __init__(self, raw, shape, signs, had, dtype, *, rank=0, output_order=None):
        super().__init__()
        self.raw, self.shape = raw, shape
        self.signs, self.had, self.compute_dtype = signs, had, dtype
        self.output_order = output_order
        if rank:
            width, count = shape
            self.lora_a = nn.Linear(width, rank, bias=False, device=raw.device)
            self.lora_b = nn.Linear(rank, count, bias=False, device=raw.device)
            nn.init.zeros_(self.lora_b.weight)
            self.dropout = nn.Dropout(.05)
        else:
            self.lora_a = None
        self.weight = None

    def forward(self, x):
        base = PackedMatmul.apply(x, self.raw, self.shape, self.signs, self.had, self.compute_dtype)
        if self.output_order is not None:
            base = base.index_select(-1, self.output_order)
        if self.lora_a is not None:
            low_rank = F.linear(self.dropout(x).to(self.compute_dtype), self.lora_a.weight.to(self.compute_dtype))
            delta = F.linear(low_rank, self.lora_b.weight.to(self.compute_dtype))
            base = base + 2 * delta
        return base


class PackedEmbedding(nn.Module):
    def __init__(self, raw, width, signs, had, dtype):
        super().__init__()
        self.raw, self.width, self.signs, self.had, self.dtype = raw, width, signs, had, dtype

    def forward(self, ids):
        with torch.no_grad():
            rotated = decode(self.raw, self.width, ids.numel(), self.dtype, ids)
            return (hadamard(rotated, self.had) * self.signs).reshape(*ids.shape, self.width)


class BonsaiPreference(nn.Module):
    def __init__(self, gguf: Path, config_json: Path, device, dtype=torch.float16):
        super().__init__()
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        config = Qwen3_5TextConfig(**json.loads(config_json.read_text())["text_config"])
        config._attn_implementation = "sdpa"
        config.use_cache = False
        config.dtype = dtype
        # Construct the original module tree without materializing dense parameters.
        with torch.device("meta"):
            self.text = Qwen3_5TextModel(config)
        self.text.rotary_emb = type(self.text.rotary_emb)(config=config, device=device)
        self.head = nn.Linear(config.hidden_size, 3, device=device)
        nn.init.normal_(self.head.weight, std=config.initializer_range)
        nn.init.zeros_(self.head.bias)
        self.projections = []
        self.layer_checkpoint = True
        self.dtype = dtype

        with gguf.open("rb") as f, mmap.mmap(f.fileno(), length=0, access=mmap.ACCESS_READ) as mm:
            meta, tensors, start = Header(f).parse(("tokenizer.ggml.bos_token_id", "tokenizer.ggml.add_bos_token"))
            self.bos = meta.get("tokenizer.ggml.bos_token_id") if meta.get("tokenizer.ggml.add_bos_token") else None
            prefix = "prism.hadamard."
            if not meta[prefix+"gdn_v_grouped"] or meta[prefix+"sign_mode"] != "explicit":
                raise ValueError("Expected the verified Bonsai Hadamard and GDN layout")
            block = meta[prefix+"block_size"]
            had = rotate(torch.eye(block), block).to(device, dtype)
            signs, begin = {}, 0
            for width in meta[prefix+"sign_widths"]:
                signs[width] = torch.tensor(meta[prefix+"sign_values"][begin:begin+width], device=device, dtype=dtype)
                begin += width
            folded = set(meta[prefix+"weight_names"])
            kheads, vheads = config.linear_num_key_heads, config.linear_num_value_heads
            hd = config.linear_value_head_dim
            tile_to_group = torch.arange(vheads, device=device).reshape(vheads//kheads, kheads).T.flatten()
            vorder = (tile_to_group[:, None] * hd + torch.arange(hd, device=device)).flatten()
            qk = 2 * config.linear_key_head_dim * kheads
            qkv_order = torch.cat([torch.arange(qk, device=device), qk+vorder])

            def bytes_for(name, count):
                start_at = start + tensors[name][2]
                return torch.from_numpy(np.frombuffer(mm[start_at:start_at+count], np.uint8).copy()).to(device)

            def dense(name):
                shape, kind, _ = tensors[name]
                count = int(np.prod(shape))
                dtypes = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}
                return bytes_for(name, count*torch.empty((), dtype=dtypes[kind]).element_size()).view(dtypes[kind]).reshape(shape[::-1])

            def frozen(module, key, value):
                expected = getattr(module, key).shape
                if value.shape != expected:
                    raise ValueError(f"{key}: {value.shape} != {expected}")
                setattr(module, key, nn.Parameter(value, requires_grad=False))

            def source(name):
                (width, count), kind, _ = tensors[name]
                if width % block or kind != 143:
                    raise ValueError(f"{name}: invalid PTQ1_0 layout")
                return bytes_for(name, count*width//128*28), (width, count)

            def project(module, attr, name, rank, order=None):
                raw, shape = source(name)
                if name not in folded:
                    raise ValueError(f"{name} is missing the verified input transform")
                width, count = shape
                if (count, width) != tuple(getattr(module, attr).weight.shape):
                    raise ValueError(f"{name} does not match {attr}")
                new = Projection(raw, shape, signs[width], had, dtype, rank=rank, output_order=order)
                setattr(module, attr, new)
                if rank:
                    self.projections.append((name, new))

            def norm(module, name, centered=True):
                value = dense(name).float()
                frozen(module, "weight", value - 1.0 if centered else value.to(dtype))

            emb, (width, _) = source("token_embd.weight")
            if "token_embd.weight" not in meta[prefix+"inverse_weight_names"]:
                raise ValueError("No inverse transform registered for token embeddings")
            self.text.embed_tokens = PackedEmbedding(emb, width, signs[width], had, dtype)
            norm(self.text.norm, "output_norm.weight")
            for i, layer in enumerate(self.text.layers):
                name = f"blk.{i}."
                norm(layer.input_layernorm, name+"attn_norm.weight")
                norm(layer.post_attention_layernorm, name+"post_attention_norm.weight")
                for attr, field in [("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")]:
                    project(layer.mlp, attr, name+field+".weight", 16)
                if layer.layer_type == "full_attention":
                    attn = layer.self_attn
                    norm(attn.q_norm, name+"attn_q_norm.weight")
                    norm(attn.k_norm, name+"attn_k_norm.weight")
                    for attr, field in [("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"),
                                        ("o_proj", "attn_output")]:
                        project(attn, attr, name+field+".weight", 16)
                else:
                    attn = layer.linear_attn
                    attn.chunk_gated_delta_rule = chunk_gated_delta_rule
                    project(attn, "in_proj_qkv", name+"attn_qkv.weight", 16, qkv_order)
                    project(attn, "in_proj_z", name+"attn_gate.weight", 0, vorder)
                    project(attn, "out_proj", name+"ssm_out.weight", 16)
                    for attr, field in [("in_proj_a","ssm_alpha"), ("in_proj_b","ssm_beta")]:
                        frozen(getattr(attn, attr), "weight", dense(name+field+".weight")[tile_to_group].to(dtype))
                    a = dense(name+"ssm_a")[tile_to_group]
                    frozen(attn, "A_log", (-a).log())
                    frozen(attn, "dt_bias", dense(name+"ssm_dt.bias")[tile_to_group])
                    frozen(attn.conv1d, "weight", dense(name+"ssm_conv1d.weight")[qkv_order].unsqueeze(1).to(dtype))
                    # The official gated norm performs FP32 RMS normalization.
                    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNormGated
                    attn.norm = Qwen3_5RMSNormGated(hd, eps=config.rms_norm_eps).to(device)
                    norm(attn.norm, name+"ssm_norm.weight", centered=False)
        dangling = [name for name,p in self.named_parameters() if p.is_meta]
        if dangling:
            raise ValueError(f"Unmaterialized parameters: {dangling}")

    def hidden(self, ids, trace=None):
        # The formal loop sends a single unpadded sequence to each replica.
        x = self.text.embed_tokens(ids)
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        pos_emb = self.text.rotary_emb(x, pos)
        for i, layer in enumerate(self.text.layers):
            if self.training and self.layer_checkpoint:
                x = checkpoint(layer, x, pos_emb, use_reentrant=False)
            else:
                x = layer(x, pos_emb)
            if trace is not None:
                trace[i] = x[0,-1].float().detach().cpu()
        return self.text.norm(x[:, -1])

    def forward(self, ids):
        return self.head(self.hidden(ids).float())

    def trainable(self):
        return {name: p for name,p in self.named_parameters() if p.requires_grad}

    def verify_projections(self):
        """Cross-check representative packed widths and derivatives against independent unpacking."""
        audited = {}
        for name, projection in self.projections:
            width,count = projection.shape
            if width in audited:
                continue
            if count < 32:
                raise ValueError(f"Too few output rows for reference: {name}")
            raw = projection.raw[:32*width//128*28]
            blocks = raw.cpu().numpy().reshape(-1,28)
            scale = blocks[:,26:].copy().view("<f2").astype(np.float32)
            lanes = [((blocks[:,begin:end].astype(np.uint16)*3**i % 256)*3//256).astype(np.int8)-1
                     for begin,end,depth in [(0,16,5),(16,24,5),(24,26,4)] for i in range(depth)]
            unpacked = torch.from_numpy((np.concatenate(lanes,axis=1)*scale).reshape(32,width)).to(raw.device)
            torch.testing.assert_close(decode(raw,width,32,torch.float32),unpacked,rtol=0,atol=0)
            signs,had = projection.signs.float(),projection.had.float()
            ref_weight = rotate(unpacked,had.shape[0])*signs
            positions = torch.arange(width,device=raw.device,dtype=torch.float32)
            inp = torch.stack((positions.sin(),positions.cos())).requires_grad_()
            actual = PackedMatmul.apply(inp,raw,(width,32),signs,had,torch.float32)
            want = F.linear(inp.detach(),ref_weight)
            grad_out = torch.cos(torch.arange(actual.numel(),device=raw.device,dtype=torch.float32)).reshape_as(actual)
            actual_dx, = torch.autograd.grad(actual,inp,grad_out)
            want_dx = grad_out @ ref_weight
            torch.testing.assert_close(actual,want,atol=1e-5,rtol=5e-4)
            torch.testing.assert_close(actual_dx,want_dx,atol=1e-5,rtol=5e-4)
            audited[width] = {"tensor":name,"output_rows":32,"decode_max_abs":0.0,
                              "forward_max_abs":float((actual.detach()-want).abs().max()),
                              "grad_input_max_abs":float((actual_dx-want_dx).abs().max())}
        if set(audited)!={5120,6144,17408}:
            raise ValueError(f"Unexpected packed input widths: {list(audited)}")
        return audited
