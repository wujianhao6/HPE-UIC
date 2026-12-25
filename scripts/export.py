"""Export tensor-only codec weights. This changes the model tag in new streams."""

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def export(source, output):
    output.mkdir(parents=True, exist_ok=True)
    hashes = []
    for rate in (10, 16, 32):
        path = source / f"joint{rate}" / "model.pt"
        dest = output / f"hpe-uic-{rate}.safetensors"
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        save_file({key: value.contiguous() for key, value in state.items()}, str(dest))
        copy = load_file(str(dest))
        if state.keys() != copy.keys() or any(
            state[k].dtype != copy[k].dtype or not torch.equal(state[k], copy[k])
            for k in state
        ):
            raise ValueError(f"Tensor mismatch in {dest}")
        hashes.append(f"{hashlib.sha256(dest.read_bytes()).hexdigest()}  {dest}")
        print(f"{path} -> {dest} ({len(copy)} tensors)")
    (output / "SHA256SUMS").write_text("\n".join(hashes) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("outputs/checkpoints"))
    args = parser.parse_args()
    export(args.runs, args.out)
