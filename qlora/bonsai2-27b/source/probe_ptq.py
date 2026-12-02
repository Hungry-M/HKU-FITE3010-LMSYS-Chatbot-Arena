"""Check one real PTQ1_0 projection and its LoRA gradients on an HKU GPU."""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


class Header:
    scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def __init__(self, stream):
        self.stream = stream

    def scalar(self, fmt):
        return struct.unpack("<" + fmt, self.stream.read(struct.calcsize("<" + fmt)))[0]

    def string(self, keep=True):
        size = self.scalar("Q")
        if keep:
            return self.stream.read(size).decode()
        self.stream.seek(size, 1)

    def field(self, kind, keep):
        if kind == 8:
            return self.string(keep)
        if kind == 9:
            item, size = self.scalar("I"), self.scalar("Q")
            if not keep and item in self.scalars:
                self.stream.seek(struct.calcsize("<" + self.scalars[item]) * size, 1)
                return None
            if keep:
                return [self.field(item, True) for _ in range(size)]
            for _ in range(size):
                self.field(item, False)
            return None
        return self.scalar(self.scalars[kind])

    def parse(self, extra_keys=()):
        if self.stream.read(4) != b"GGUF" or self.scalar("I") != 3:
            raise ValueError("Expected GGUF v3")
        count, nfields = self.scalar("Q"), self.scalar("Q")
        meta, tensors = {}, {}
        for _ in range(nfields):
            key = self.string()
            wanted = key.startswith("prism.hadamard.") or key == "general.alignment" or key in extra_keys
            value = self.field(self.scalar("I"), wanted)
            if wanted:
                meta[key] = value
        for _ in range(count):
            name = self.string()
            shape = [self.scalar("Q") for _ in range(self.scalar("I"))]
            tensors[name] = (shape, self.scalar("I"), self.scalar("Q"))
        align = meta.get("general.alignment", 32)
        start = (self.stream.tell() + align - 1) // align * align
        return meta, tensors, start


def rotate(x, block):
    part = x.reshape(-1, block)
    stride = 1
    while stride < block:
        a, b = part.reshape(-1, 2, stride).unbind(dim=1)
        part = torch.stack((a + b, a - b), dim=1).reshape(-1, block)
        stride *= 2
    return part.reshape_as(x) / math.sqrt(block)


def load_slice(path, rows):
    with path.open("rb") as f:
        meta, tensors, start = Header(f).parse()
        name = "blk.0.ffn_gate.weight"
        (width, total_rows), kind, offset = tensors[name]
        if name not in meta["prism.hadamard.weight_names"] or name in meta.get("prism.hadamard.inverse_weight_names", []):
            raise ValueError("Unexpected projection basis")
        block = meta["prism.hadamard.block_size"]
        if rows > total_rows or width % block or meta["prism.hadamard.sign_mode"] != "explicit":
            raise ValueError("Unexpected projection layout")
        # Check the stored tensor extent before interpreting the PTQ1_0 blocks.
        next_offset = min(off for _, _, off in tensors.values() if off > offset)
        extent = total_rows * width // 128 * 28
        if not 0 <= next_offset - offset - extent < meta.get("general.alignment", 32):
            raise ValueError("Tensor extent does not match PTQ1_0")
        widths = meta["prism.hadamard.sign_widths"]
        first = sum(widths[:widths.index(width)])
        signs = np.array(meta["prism.hadamard.sign_values"][first:first+width], dtype=np.float32)
        if not np.isin(signs, [-1, 1]).all():
            raise ValueError("Invalid signs")
        f.seek(start + offset)
        raw = np.frombuffer(f.read(rows * width // 128 * 28), np.uint8).reshape(-1, 28)
    scale = raw[:, 26:].copy().view("<f2").astype(np.float32)
    trits = []
    for a, b, digits in [(0, 16, 5), (16, 24, 5), (24, 26, 4)]:
        lane = raw[:, a:b].astype(np.uint16)
        for j in range(digits):
            trits.append(((lane * 3**j % 256) * 3 // 256).astype(np.int8) - 1)
    weights = (np.concatenate(trits, axis=1) * scale).reshape(rows, width)
    if not np.isfinite(weights).all() or not np.any(weights):
        raise ValueError("Invalid decoded weights")
    return weights, signs, block, name, kind


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gguf", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    w, signs, block, name, kind = load_slice(args.gguf, 128)
    w, signs = torch.tensor(w, device="cuda"), torch.tensor(signs, device="cuda")
    width = w.shape[1]
    x = torch.randn(32, width, device="cuda", requires_grad=True)
    a = torch.nn.Parameter(torch.randn(16, width, device="cuda") / math.sqrt(width))
    b = torch.nn.Parameter(torch.zeros(128, 16, device="cuda"))
    opt = torch.optim.AdamW([a, b], lr=1e-3)
    target = torch.randn(32, 128, device="cuda")
    # Reference applies the inverse basis change to weights outside autograd.
    ref_weight = rotate(w, block) * signs
    error = (F.linear(rotate(x.detach()*signs, block), w) - F.linear(x.detach(), ref_weight)).abs().max().item()
    gradients = []
    for _ in range(2):
        base = F.linear(rotate(x*signs, block), w)
        y = base + 2 * F.linear(F.linear(x, a), b)
        loss = F.mse_loss(y, target)
        loss.backward()
        reference_dx = 2 * (y.detach() - target) @ (ref_weight + 2 * (b @ a).detach()) / y.numel()
        torch.testing.assert_close(x.grad, reference_dx, atol=1e-6, rtol=1e-3)
        gradients.append([float(p.grad.norm().item()) for p in (a, b, x)])
        opt.step()
        opt.zero_grad(set_to_none=True)
        x.grad = None
    if error > 1e-3 or not np.isfinite(gradients).all() or min(gradients[-1]) <= 0:
        raise ValueError((error, gradients))
    result = dict(model_file=args.gguf.name, gpu=torch.cuda.get_device_name(), projection=name,
                  gguf_type_id=kind, slice_rows=128, input_width=width, rank=16, block=block,
                  dtype="fp32 reference", input="synthetic activations", optimizer_steps=2,
                  forward_max_abs=error, gradient_norms_A_B_input=gradients,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated())
    args.receipt.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
