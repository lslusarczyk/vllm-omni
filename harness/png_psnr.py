"""Usage: python png_psnr.py REF.png OTHER.png... Prints PSNR of each image against REF."""

import sys

import numpy as np
from PIL import Image

ref = np.asarray(Image.open(sys.argv[1]).convert("RGB"), dtype=np.float64)
for path in sys.argv[2:]:
    mse = np.mean((ref - np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)) ** 2)
    print(f"{path} vs {sys.argv[1]}: PSNR {10 * np.log10(255**2 / mse) if mse else float('inf'):.1f} dB")
