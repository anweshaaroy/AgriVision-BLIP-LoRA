#!/usr/bin/env python
"""Step 2 - choose the tiles used in the experiments and extract their images.

* CV pool  (``data.n_images``):   stratified by dominant anomaly type.
* dev pool (``data.n_dev_images``): tiles from a disjoint set of fields, used only
  for the LoRA hyper-parameter sweep, so tuning never touches CV test tiles.

Only the RGB/NIR JPEGs of the selected tiles are extracted from the 21 GB
archive (streamed over HTTPS, nothing else is written to disk).

    python scripts/02_select_and_extract.py
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agriblip.config import load_config  # noqa: E402
from agriblip.data.splits import select_pools  # noqa: E402

ARCHIVE_URL = ("https://intelinair-data-releases.s3.amazonaws.com/agriculture-vision/"
               "cvpr_challenge_2021/supervised/Agriculture-Vision-2021.tar.gz")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    ap.add_argument("--no-extract", action="store_true", help="only write the pool table")
    ap.add_argument("--bands", nargs="+", default=["rgb", "nir"])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    work = Path(cfg.paths.work_dir)

    ann = pd.read_csv(work / "annotations.csv.gz", keep_default_na=False)
    cv, dev = select_pools(ann, cfg.data.n_images, cfg.data.n_dev_images, cfg.data.min_valid_frac, cfg.seed)
    pools = pd.concat([cv.assign(pool="cv"), dev.assign(pool="dev")], ignore_index=True)
    pools.to_csv(work / "pools.csv", index=False)
    print(f"cv pool: {len(cv)} tiles / {cv.field_id.nunique()} fields;  "
          f"dev pool: {len(dev)} tiles / {dev.field_id.nunique()} fields")
    print(pools.groupby(["pool", "dominant"]).size().unstack(0).fillna(0).astype(int))

    if args.no_extract:
        return
    root = Path(cfg.paths.data_root)
    members = [f"Agriculture-Vision-2021/{r.orig_split}/images/{b}/{r.image_id}.jpg"
               for r in pools.itertuples() for b in args.bands
               if not (root / r.orig_split / "images" / b / f"{r.image_id}.jpg").exists()]
    if not members:
        print("all images already extracted")
        return
    lst = work / "members.txt"
    lst.write_text("\n".join(members) + "\n")
    print(f"streaming archive to extract {len(members)} files ...")
    dest = root.parent
    cmd = f'curl -sS "{ARCHIVE_URL}" | tar -xz -C "{dest}" -T "{lst}"'
    subprocess.run(cmd, shell=True, check=False)
    missing = [m for m in members if not (dest / m).exists()]
    print(f"done; {len(members) - len(missing)} extracted, {len(missing)} missing")


if __name__ == "__main__":
    main()
