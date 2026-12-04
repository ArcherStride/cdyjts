# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .. import DATA

URL = "https://zenodo.org/records/10519652/files/bloodmnist_64.npz"
CELLS = ((1923, (17, 49, 15, 47)), (7623, (9, 55, 10, 56)))  # training index and crop (y0, y1, x0, x1)
MAG = 1.84  # device pixels per source pixel


def main():
    npz = DATA / "_raw/bloodmnist_64.npz"
    if not npz.exists():
        npz.parent.mkdir(parents=True, exist_ok=True)
        partial = npz.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.replace(npz)
    with np.load(npz) as data:
        images = data["train_images"]

    out = []
    for idx, (y0, y1, x0, x1) in CELLS:
        rgb = images[idx]
        density = 1.0 - np.asarray(Image.fromarray(rgb[y0:y1, x0:x1]).convert("L"), dtype=np.float64) / 255.0
        edges = np.concatenate([density[0], density[-1], density[:, 0], density[:, -1]])
        density = np.clip(density - np.median(edges), 0.0, None)
        side = round(density.shape[0] * MAG)
        cell = torch.from_numpy(density / density.max())[None, None]
        out.append(F.interpolate(cell, (side, side), mode="bilinear")[0, 0])

    shape = max(d.shape[-1] for d in out)
    canvas = torch.zeros(len(out), shape, shape, dtype=torch.float64)
    for c, d in zip(canvas, out):
        lo = (shape - d.shape[-1]) // 2
        c[lo : lo + d.shape[-1], lo : lo + d.shape[-1]] = d
    for i, cell in enumerate(canvas, start=1):
        torch.save(cell, DATA / f"cell{i}.pt")


if __name__ == "__main__":
    main()
