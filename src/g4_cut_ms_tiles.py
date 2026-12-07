"""
g4_cut_ms_tiles.py - Group 4: re-cut the labelled Philippine tiles with extra bands.

The labelled PNG tiles are RGB only (B04, B03, B02). E4 (band ablation) and E5
(normalisation) need the same tiles with NIR and SWIR, and E5 needs raw reflectance.
This script cuts the SAME tile positions again from the SAME scenes and saves the raw
values (after the L2A offset, before any stretch) for six bands:

    B04, B03, B02, B08  (10 m)      B11, B12  (20 m, resampled to 10 m)

Position, offset and nodata handling are copied from g4_cut_tiles.py, so the RGB
channels reproduce the existing PNGs exactly. The script CHECKS this: it rebuilds the
0-3000 stretch from the saved values and compares it with the PNG of every tile.

Usage (from the IP folder, with the .venv that has rasterio):
  python g4_cut_ms_tiles.py ^
     --split ..\\group-repo\\ph_tiles\\ph_split.csv ^
     --png-dir ..\\group-repo\\ph_tiles ^
     --safe CEB="scenes\\Cebu.SAFE" CLZ="scenes\\Central Luzon (Pampanga and Bulacan).SAFE" ^
     --out ph_ms

Output (in --out):
  ph_ms_tiles.npz   x: (N, 64, 64, 6) uint16 raw reflectance DN after offset
                    bands: array of band names, tile_file: array of names (sorted)
  ph_ms_tiles.csv   tile_file, region, label, block, split_r1..split_r5 (same rows)
  ph_ms_meta.json   offsets, bands, resampling, check result
"""
import argparse, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling
from PIL import Image

SIZE = 64
BANDS_10 = ["B04", "B03", "B02", "B08"]
BANDS_20 = ["B11", "B12"]
BANDS = BANDS_10 + BANDS_20
FNAME = re.compile(r"^(?P<region>[A-Z]+)_(?P<date>\d{8})_(?P<tile>\w+?)_r(?P<r>\d{5})_c(?P<c>\d{5})\.png$")


def find_band(safe, name, res):
    hits = sorted(Path(safe).glob(f"GRANULE/*/IMG_DATA/{res}/*_{name}_{res[1:]}.jp2"))
    if not hits:
        sys.exit(f"Could not find {name} at {res} inside {safe}")
    return hits[0]


def read_offset(safe):
    xml = (Path(safe) / "MTD_MSIL2A.xml").read_text(encoding="utf-8")
    m = re.search(r"<BOA_ADD_OFFSET[^>]*>\s*([^<]+?)\s*</BOA_ADD_OFFSET>", xml, re.I)
    return int(float(m.group(1))) if m else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="ph_split.csv (or labels.csv): tile_file, region, ...")
    ap.add_argument("--png-dir", required=True, help="ph_tiles folder with the class folders (for the check)")
    ap.add_argument("--safe", nargs="+", required=True, help='REGION="path.SAFE" pairs, e.g. CEB="scenes/Cebu.SAFE"')
    ap.add_argument("--out", required=True)
    ap.add_argument("--offset", type=int, default=None, help="override the reflectance offset")
    ap.add_argument("--lo", type=float, default=0.0)
    ap.add_argument("--hi", type=float, default=3000.0)
    args = ap.parse_args()

    safes = {}
    for item in args.safe:
        k, _, v = item.partition("=")
        safes[k.strip()] = v.strip().strip('"')
    df = pd.read_csv(args.split).sort_values("tile_file").reset_index(drop=True)
    miss = sorted(set(df["region"]) - set(safes))
    if miss:
        sys.exit(f"No --safe given for region(s): {miss}")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    x = np.zeros((len(df), SIZE, SIZE, len(BANDS)), dtype=np.uint16)
    offsets, bad = {}, []
    for region, sub in df.groupby("region"):
        safe = safes[region]
        offset = read_offset(safe) if args.offset is None else args.offset
        offsets[region] = offset
        p10 = [find_band(safe, b, "R10m") for b in BANDS_10]
        p20 = [find_band(safe, b, "R20m") for b in BANDS_20]
        print(f"{region}: {len(sub)} tiles, offset {offset}, scene {p10[0].parents[2].name}")
        srcs10 = [rasterio.open(p) for p in p10]
        srcs20 = [rasterio.open(p) for p in p20]
        try:
            for i, tf in zip(sub.index, sub["tile_file"]):
                m = FNAME.match(tf)
                if not m:
                    sys.exit(f"cannot parse tile name {tf}")
                r0, c0 = int(m["r"]), int(m["c"])
                w10 = Window(c0, r0, SIZE, SIZE)
                a = [s.read(1, window=w10).astype("float32") for s in srcs10]
                w20 = Window(c0 // 2, r0 // 2, SIZE // 2, SIZE // 2)
                b = [s.read(1, window=w20, out_shape=(SIZE, SIZE),
                            resampling=Resampling.bilinear).astype("float32") for s in srcs20]
                arr = np.stack(a + b, axis=-1)
                if (arr[..., :3] == 0).all(axis=-1).any():
                    bad.append(tf)
                x[i] = np.clip(arr + offset, 0, 65535).astype(np.uint16)
        finally:
            for s in srcs10 + srcs20:
                s.close()
    if bad:
        print(f"WARNING: {len(bad)} tiles had no-data pixels (they should have been dropped): {bad[:5]}")

    # check: RGB channels must reproduce the existing PNGs exactly
    mism = []
    for i, row in df.iterrows():
        png = np.asarray(Image.open(Path(args.png_dir) / row["path"]).convert("RGB"))
        rgb = np.clip((x[i, ..., :3].astype("float32") - args.lo) / (args.hi - args.lo), 0, 1)
        rgb = (rgb * 255).astype("uint8")
        if not np.array_equal(rgb, png):
            mism.append((row["tile_file"], int(np.abs(rgb.astype(int) - png.astype(int)).max())))
    ok = not mism
    print(f"PNG check: {len(df) - len(mism)} of {len(df)} tiles identical to the existing PNGs"
          + ("" if ok else f"; MISMATCHES: {mism[:5]}"))

    np.savez_compressed(out / "ph_ms_tiles.npz", x=x, bands=np.array(BANDS),
                        tile_file=df["tile_file"].to_numpy(str))
    df.to_csv(out / "ph_ms_tiles.csv", index=False)
    (out / "ph_ms_meta.json").write_text(json.dumps({
        "bands": BANDS, "shape": list(x.shape), "dtype": "uint16",
        "values": "L2A digital numbers after adding BOA_ADD_OFFSET, clipped at 0; no stretch",
        "offsets": offsets, "resampling_20m_to_10m": "bilinear",
        "png_check_identical": len(df) - len(mism), "png_check_total": len(df),
        "png_check_ok": ok, "source_split_csv": str(args.split)}, indent=2))
    print(f"saved {out / 'ph_ms_tiles.npz'}  {x.shape}")
    if not ok:
        sys.exit("PNG check failed: do not use these tiles until the cause is found")


if __name__ == "__main__":
    main()
