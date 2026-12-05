"""Load the already verified Windows checkpoint a tensor at a time."""
import argparse
from pathlib import Path
import json
import runpy
import struct
import sys

import torch
from transformers import modeling_utils

runner = Path(__file__).resolve().with_name("run_react_f0.py")
parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument("--snapshot", type=Path, required=True)
options, _ = parser.parse_known_args()
snapshot = (options.snapshot / "model.safetensors").resolve()
native_open = modeling_utils.safe_open


class TensorSlice:
    def __init__(self, file, offset, info):
        self.file = file
        self.offset = offset
        self.info = info

    def get_dtype(self):
        return self.info["dtype"]

    def get_shape(self):
        return self.info["shape"]

    def __getitem__(self, index):
        if self.get_dtype() != "BF16":
            raise ValueError("Pinned checkpoint tensors must use BF16")
        start, end = self.info["data_offsets"]
        buffer = bytearray(end - start)
        with self.file.open("rb") as source:
            source.seek(self.offset + start)
            if source.readinto(buffer) != len(buffer):
                raise OSError("Incomplete read from the verified checkpoint")
        tensor = torch.frombuffer(buffer, dtype=torch.bfloat16).reshape(self.get_shape())
        return tensor[index]


class StreamedCheckpoint:
    def __init__(self, file):
        self.file = file
        with file.open("rb") as fh:
            length = struct.unpack("<Q", fh.read(8))[0]
            self.info = json.loads(fh.read(length))
        self.offset = length + 8

    def keys(self):
        return [key for key in self.info if key != "__metadata__"]

    def metadata(self):
        return self.info.get("__metadata__", {})

    def get_slice(self, key):
        return TensorSlice(self.file, self.offset, self.info[key])

    def get_tensor(self, key):
        return self.get_slice(key)[...]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def open_weight(file, framework, device="cpu"):
    path = Path(file).resolve()
    if framework == "pt" and str(device) == "cpu" and path == snapshot:
        return StreamedCheckpoint(path)
    return native_open(file, framework=framework, device=device)


modeling_utils.safe_open = open_weight
sys.argv = [str(runner), *sys.argv[1:]]
print("Windows loader: bounded tensor reads from the verified BF16 snapshot; original NF4 conversion and adapter.", flush=True)
runpy.run_path(str(runner), run_name="__main__")
