"""Write small PNG previews of the saved outputs of a matrix run.

Usage: make_samples.py RUN_DIR OUT_DIR [--seed 43] [--size 224]

For every case directory in RUN_DIR, the output of `--seed` in each mode becomes
OUT_DIR/<case>/<mode>.png. A video contributes its middle frame.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

MODES = ("eager", "compile", "tt")


def frame(array: np.ndarray) -> np.ndarray:
    array = np.squeeze(array.astype(np.float32))
    if array.ndim == 4:
        array = array[array.shape[0] // 2]
    if array.shape[0] == 3 and array.shape[-1] != 3:
        array = np.moveaxis(array, 0, -1)
    if array.max() > 1.5:
        array = array / 255
    elif array.min() < 0:
        array = (array + 1) / 2
    return (np.clip(array, 0, 1) * 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    for case in sorted(p for p in args.run_dir.iterdir() if p.is_dir()):
        for mode in MODES:
            source = case / f"{mode}_seed{args.seed}.npy"
            if not source.exists():
                continue
            image = Image.fromarray(frame(np.load(source)))
            image.thumbnail((args.size, args.size))
            target = args.out_dir / case.name / f"{mode}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            image.save(target, optimize=True)


if __name__ == "__main__":
    main()
