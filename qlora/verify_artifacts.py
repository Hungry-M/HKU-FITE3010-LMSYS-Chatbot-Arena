"""Check the byte fingerprints of the enrolled QLoRA release artifacts."""

from hashlib import sha256
import json
from pathlib import Path


def main():
    folder = Path(__file__).resolve().parent
    root = folder.parent
    entries = json.loads((folder / "artifacts.json").read_bytes())
    for name, metadata in sorted(entries.items()):
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Artifact path leaves the repository: {name}")
        content = path.read_bytes()
        if len(content) != metadata["bytes"] or sha256(content).hexdigest() != metadata["sha256"]:
            raise ValueError(f"Artifact digest mismatch: {name}")
    print(f"Verified {len(entries)} QLoRA artifacts.")


if __name__ == "__main__":
    main()
