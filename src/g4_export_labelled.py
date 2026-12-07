"""Export the labelled Philippine tiles into class folders that Keras can load.

Usage (from the IP folder):
  python g4_export_labelled.py --labels data/labels/labels_for_model.csv --tiles-root data --out data/ph_labelled

Result:
  data/ph_labelled/<class_name>/<tile>.png   (717 labelled tiles, 7 classes)
  data/ph_labelled/labels.csv                (tile_file, region, label, path)
  data/ph_labelled/SHA256SUMS.txt            (checksum of every tile)
Load with: keras.utils.image_dataset_from_directory("data/ph_labelled", image_size=(64, 64), shuffle=False)
"""
import argparse, csv, hashlib, shutil
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--labels", default="data/labels/labels_for_model.csv")
p.add_argument("--tiles-root", default="data")
p.add_argument("--out", default="data/ph_labelled")
a = p.parse_args()

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
rows, sums, missing = [], [], 0
with open(a.labels, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        src = Path(a.tiles_root) / f"tiles_{r['region']}" / "tiles" / r["tile_file"]
        if not src.exists():
            print("missing:", src); missing += 1; continue
        dst = out / r["label"] / r["tile_file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        sums.append(f"{hashlib.sha256(dst.read_bytes()).hexdigest()}  {r['label']}/{r['tile_file']}")
        rows.append({"tile_file": r["tile_file"], "region": r["region"], "label": r["label"],
                     "path": f"{r['label']}/{r['tile_file']}"})
with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["tile_file", "region", "label", "path"]); w.writeheader(); w.writerows(rows)
(out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
print(f"copied {len(rows)} tiles, missing {missing}, into {out}")
