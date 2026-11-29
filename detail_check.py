"""Detail-size vs receptive-field check for the EuroSAT small CNN.

Run from the repo root:
  python detail_check.py --data data --input-size 64

What it does
1. For each class, picks 4 random validation tiles and saves a zoomed sheet with a
   pixel grid (results/detail_check/<class>.png). Open these and count how many
   pixels wide the smallest feature that identifies the class is.
   If --input-size is not 64, each tile is also shown after resizing, so you can
   check the detail is still several pixels wide at the size the model sees.
2. Computes the theoretical receptive field of small_cnn (read from src/common.py)
   after each layer, plus the same model with a 4th conv block.
3. Writes results/detail_check/detail_table.csv for you to fill in.
"""
import argparse, csv, random, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PIXEL_M = 10  # Sentinel-2 RGB bands are 10 m per pixel


# ---------- 1. Zoomed tiles with a pixel grid ----------
def grid_axes(ax, img, title):
    h, w = img.shape[:2]
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, w, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, h, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.15, alpha=0.5)
    step = 8 if w <= 64 else 32
    ax.set_xticks(np.arange(0, w, step)); ax.set_yticks(np.arange(0, h, step))
    ax.tick_params(labelsize=6)
    ax.set_title(title, fontsize=8)


def make_sheets(data, split, input_size, n, seed, out):
    random.seed(seed)
    classes = sorted(d.name for d in (Path(data) / split).iterdir() if d.is_dir() and not d.name.startswith("_"))
    for cls in classes:
        files = sorted(p for p in (Path(data) / split / cls).glob("*.png") if "(1)" not in p.name)
        pick = random.sample(files, min(n, len(files)))
        cols = 2 if input_size != 64 else 1
        fig, axes = plt.subplots(len(pick), cols, figsize=(5 * cols, 5 * len(pick)), squeeze=False)
        for r, f in enumerate(pick):
            img = np.asarray(Image.open(f).convert("RGB"))
            grid_axes(axes[r][0], img, f"{f.name}  native 64x64 (1 px = {PIXEL_M} m)")
            if cols == 2:
                rs = np.asarray(Image.fromarray(img).resize((input_size, input_size), Image.BILINEAR))
                grid_axes(axes[r][1], rs, f"resized to {input_size}x{input_size} (x{input_size / 64:.2f})")
        fig.tight_layout()
        fig.savefig(out / f"{cls}.png", dpi=150)
        plt.close(fig)
    return classes


# ---------- 2. Receptive field ----------
def layers_from_model():
    """(name, kernel, stride) for every conv/pool layer of small_cnn in src/common.py."""
    sys.path.insert(0, "src")
    from common import small_cnn
    from keras import layers
    model = small_cnn((64, 64, 3), 10)
    out = []
    for l in model.layers:
        if isinstance(l, layers.Conv2D):
            out.append((l.name, l.kernel_size[0], l.strides[0]))
        elif isinstance(l, (layers.MaxPooling2D, layers.AveragePooling2D)):
            out.append((l.name, l.pool_size[0], l.strides[0]))
    return out


def receptive_field(layer_list, input_size):
    """r_out = r_in + (k - 1) * j_in ;  j_out = j_in * s   (r = RF in input pixels, j = jump)."""
    r, j, size, rows = 1, 1, input_size, []
    for name, k, s in layer_list:
        r, j = r + (k - 1) * j, j * s
        size = size // s
        rows.append((name, k, s, r, j, size))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="val")
    ap.add_argument("--input-size", type=int, default=64)
    ap.add_argument("--n", type=int, default=4, help="tiles per class")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path("results/detail_check"); out.mkdir(parents=True, exist_ok=True)
    classes = make_sheets(args.data, args.split, args.input_size, args.n, args.seed, out)
    print(f"Saved zoomed tiles for {len(classes)} classes to {out}/")

    try:
        base = layers_from_model()
    except Exception as e:  # keras not installed etc.
        print(f"(Could not read src/common.py: {e}; using the primer's architecture)")
        base = [("conv1", 3, 1), ("pool1", 2, 2), ("conv2", 3, 1), ("pool2", 2, 2),
                ("last_conv", 3, 1), ("pool3", 2, 2)]
    four = base + [("conv4 (hypothetical)", 3, 1), ("pool4 (hypothetical)", 2, 2)]

    print(f"\nReceptive field, input {args.input_size}x{args.input_size}")
    print(f"{'layer':22s} {'k':>2s} {'s':>2s} {'RF px':>6s} {'jump':>5s} {'map':>5s}")
    rf_rows = receptive_field(four, args.input_size)
    for name, k, s, r, j, size in rf_rows:
        print(f"{name:22s} {k:2d} {s:2d} {r:6d} {j:5d} {size:3d}x{size}")

    def rf_after(n_blocks):  # RF of the last conv in block n (what its filters see)
        convs = [row for row in rf_rows if row[1] == 3]
        return convs[n_blocks - 1][3]

    rf3, rf4 = rf_after(3), rf_after(4)
    scale = args.input_size / 64
    with open(out / "detail_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "smallest distinguishing detail", "tile(s) measured",
                    "width px (native 64)", "width m (x10)", f"width px at input {args.input_size} (x{scale:.2f})",
                    "several px? (>=3)", "RF 3 blocks (last conv)", "RF 4 blocks",
                    "fits in RF 3?", "fits in RF 4?", "notes"])
        for c in classes:
            w.writerow([c, "", "", "", "", "", "", rf3, rf4, "", "", ""])
    print(f"\nLast-conv RF: 3 blocks = {rf3} px, 4 blocks = {rf4} px (input pixels)")
    print(f"Table template: {out / 'detail_table.csv'}")


if __name__ == "__main__":
    main()
