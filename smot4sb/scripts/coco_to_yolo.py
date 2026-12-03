#!/usr/bin/env python3
"""Convert SMOT4SB's COCO-style train/val annotations into an Ultralytics YOLO dataset.

SMOT4SB (MVA2025, https://github.com/IIM-TTIJ/MVA2025-SMOT4SB) ships per-frame COCO
annotations with an extra `video_id`/`track_id` on top of the usual `image_id`/`bbox`.
For training a plain detector (Y11T etc. via this repo's train.py), the track IDs don't
matter -- every frame is just an image with bird boxes, same as MVA2023/SOD4SB.

Expected input: the already-split train.json/val.json produced by the baseline repo's
`scripts/prepare_dataset.py` (80/20 video-level split of SMOT4SB/annotations/train.json),
e.g. MVA2025-SMOT4SB/OC_SORT/datasets/SMOT4SB/annotations/{train,val}.json. Image paths
are resolved from each COCO entry's `file_name`, relative to --images-root (the SMOT4SB
dataset's own image tree, not the symlinked OC_SORT copy, to avoid depending on symlinks).

Only `category_id == 1` (bird, the sole class in this challenge) is expected; this script
remaps whatever category ids are present to a single class 0 and does not try to be a
general COCO converter.

Example:
    python coco_to_yolo.py \
        --train-json ../MVA2025-SMOT4SB/datasets/SMOT4SB/annotations/train.json \
        --val-json   ../MVA2025-SMOT4SB/datasets/SMOT4SB/annotations/val.json \
        --images-root ../MVA2025-SMOT4SB/datasets/SMOT4SB \
        --out-dir datasets/SMOT4SB-det
"""

import argparse
import json
from pathlib import Path


def convert_split(json_path: Path, images_root: Path, out_dir: Path, split: str) -> int:
    with open(json_path) as f:
        coco = json.load(f)

    images_by_id = {img["id"]: img for img in coco["images"]}
    labels_by_image = {}
    for ann in coco["annotations"]:
        labels_by_image.setdefault(ann["image_id"], []).append(ann)

    img_out = out_dir / "images" / split
    lbl_out = out_dir / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    n_written = 0
    for image_id, img in images_by_id.items():
        src = images_root / img["file_name"]
        if not src.exists():
            print(f"[skip] image manquante: {src}")
            continue

        w, h = img["width"], img["height"]
        dest_name = f"{image_id:012d}{src.suffix}"
        dest = img_out / dest_name
        if not dest.exists():
            dest.symlink_to(src.resolve())

        lines = []
        for ann in labels_by_image.get(image_id, []):
            x, y, bw, bh = ann["bbox"]  # COCO: top-left x,y, width, height (absolute px)
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            nbw, nbh = bw / w, bh / h
            lines.append(f"0 {cx:.6f} {cy:.6f} {nbw:.6f} {nbh:.6f}")

        (lbl_out / f"{image_id:012d}.txt").write_text("\n".join(lines))
        n_written += 1

    return n_written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-json", type=str, required=True)
    parser.add_argument("--val-json", type=str, required=True)
    parser.add_argument("--images-root", type=str, required=True, help="Root dir that image file_name's in the COCO json resolve against")
    parser.add_argument("--out-dir", type=str, required=True, help="Where to write images/<split> and labels/<split>")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    images_root = Path(args.images_root).resolve()

    n_train = convert_split(Path(args.train_json), images_root, out_dir, "train")
    n_val = convert_split(Path(args.val_json), images_root, out_dir, "val")
    print(f"train: {n_train} images, val: {n_val} images -> {out_dir}")

    yaml_path = out_dir / "SMOT4SB-det.yaml"
    yaml_path.write_text(
        "path: " + str(out_dir) + "\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: bird\n"
    )
    print(f"dataset yaml -> {yaml_path}")


if __name__ == "__main__":
    main()
