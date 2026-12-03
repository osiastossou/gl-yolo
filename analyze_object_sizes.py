#!/usr/bin/env python3
"""Compute the small/medium/large object-size ratio of YOLO-format datasets.

Reads the images+labels of one or more Ultralytics dataset YAMLs (DOTAv1.5-split.yaml,
VisDrone.yaml, MVA.yaml, ...), measures the pixel area of every annotated object (axis-aligned
YOLO boxes "cls x y w h", or oriented/OBB polygons "cls x1 y1 x2 y2 x3 y3 x4 y4"), and buckets
each instance into small/medium/large using the COCO-style area thresholds (32x32 / 96x96 px by
default, overridable). Useful to characterize, per dataset and per class, how dominated by tiny
objects a dataset is (cf. DOTA v1.5: tiny objects <10px added vs v1.0; VisDrone: 68% of objects
<32x32px).

Does not import ultralytics (avoids pulling in cv2/torch) -- only PyYAML, Pillow, pandas.

Only the train/val splits are analyzed by default (test often has no public labels, and in
MVA.yaml "test" is literally an alias of "val" -- counting it in would double-count instances).

Examples:
    python analyze_object_sizes.py                                  # DOTAv1.5-split, VisDrone, MVA
    python analyze_object_sizes.py --yaml ultralytics/cfg/datasets/DOTAv1.5.yaml
    python analyze_object_sizes.py --per-class                       # breakdown by class too
    python analyze_object_sizes.py --splits train,val,test           # include test too
    python analyze_object_sizes.py --small-thresh 16 --medium-thresh 64   # custom side (px) cutoffs
    python analyze_object_sizes.py --no-plot                         # skip the matplotlib PNGs (saved by default)
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_YAMLS = [
    "ultralytics/cfg/datasets/DOTAv1.5-split.yaml",
    "ultralytics/cfg/datasets/VisDrone.yaml",
    "ultralytics/cfg/datasets/MVA.yaml",
]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".bmp", ".tif", ".tiff")

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - cosmetic fallback only

    def tqdm(iterable, **kwargs):
        return iterable


def images_dir_to_labels_dir(images_dir: Path) -> Path:
    """Mirror Ultralytics' img2label_paths: swap the 'images' path component for 'labels'."""
    parts = ["labels" if p == "images" else p for p in images_dir.parts]
    return Path(*parts)


def polygon_area_px(coords_norm, w, h):
    """Shoelace formula on a normalized (x1,y1,x2,y2,...) polygon, scaled to pixel size."""
    pts = [(coords_norm[i] * w, coords_norm[i + 1] * h) for i in range(0, len(coords_norm), 2)]
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def bucket(area_px, small_thresh, medium_thresh):
    if area_px < small_thresh**2:
        return "small"
    if area_px < medium_thresh**2:
        return "medium"
    return "large"


def load_dataset_yaml(yaml_path: Path, datasets_dir: Path, wanted_splits):
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = datasets_dir / cfg["path"]
    names = cfg.get("names", {})
    splits = {}
    for split in wanted_splits:
        rel = cfg.get(split)
        if not rel:
            continue
        images_dir = root / rel
        if images_dir.exists():
            splits[split] = images_dir
    return names, splits


def analyze_split(images_dir: Path, split: str, names: dict, small_thresh: float, medium_thresh: float, desc: str):
    labels_dir = images_dir_to_labels_dir(images_dir)
    label_files = sorted(labels_dir.glob("*.txt"))
    rows = []
    n_missing_img, n_malformed = 0, 0

    for lf in tqdm(label_files, desc=desc, unit="img"):
        img_path = next((images_dir / f"{lf.stem}{ext}" for ext in IMG_EXTS if (images_dir / f"{lf.stem}{ext}").exists()), None)
        if img_path is None:
            n_missing_img += 1
            continue
        with Image.open(img_path) as im:
            w, h = im.size

        for line in lf.read_text(encoding="utf-8").strip().splitlines():
            tokens = line.split()
            if len(tokens) < 5:
                n_malformed += 1
                continue
            cls_id = int(float(tokens[0]))
            coords = [float(t) for t in tokens[1:]]

            if len(coords) == 4:  # axis-aligned YOLO box: x y w h (normalized)
                area_px = (coords[2] * w) * (coords[3] * h)
            elif len(coords) >= 6 and len(coords) % 2 == 0:  # OBB / polygon
                area_px = polygon_area_px(coords, w, h)
            else:
                n_malformed += 1
                continue

            rows.append((split, names.get(cls_id, cls_id), area_px, bucket(area_px, small_thresh, medium_thresh)))

    return rows, n_missing_img, n_malformed


def size_pct(size_series):
    return size_series.value_counts(normalize=True).reindex(["small", "medium", "large"]).fillna(0) * 100


def summarize(rows, dataset_name):
    df = pd.DataFrame(rows, columns=["split", "class", "area_px", "size"])
    total = len(df)
    overall = size_pct(df["size"])
    overall_df = pd.DataFrame(
        {
            "dataset": dataset_name,
            "n_instances": total,
            "small_pct": overall["small"],
            "medium_pct": overall["medium"],
            "large_pct": overall["large"],
            "median_area_px": df["area_px"].median() if total else float("nan"),
        },
        index=[0],
    )

    per_class_df = None
    if total:
        per_class = df.groupby("class")["size"].value_counts(normalize=True).unstack().reindex(columns=["small", "medium", "large"]).fillna(0) * 100
        counts = df.groupby("class").size().rename("n_instances")
        per_class_df = per_class.join(counts).reset_index().rename(columns={"small": "small_pct", "medium": "medium_pct", "large": "large_pct"})
        per_class_df.insert(0, "dataset", dataset_name)

    per_split_df = None
    if total:
        per_split = df.groupby("split")["size"].value_counts(normalize=True).unstack().reindex(columns=["small", "medium", "large"]).fillna(0) * 100
        counts = df.groupby("split").size().rename("n_instances")
        per_split_df = per_split.join(counts).reset_index().rename(columns={"small": "small_pct", "medium": "medium_pct", "large": "large_pct"})
        per_split_df.insert(0, "dataset", dataset_name)

    return overall_df, per_class_df, per_split_df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", default=",".join(DEFAULT_YAMLS), help="comma-separated list of dataset YAML paths (relative to repo root or absolute)")
    ap.add_argument("--datasets-dir", default=str(REPO_ROOT / "datasets"), help="root dir the YAMLs' 'path:' is relative to")
    ap.add_argument("--small-thresh", type=float, default=32, help="side (px) under which an object is 'small' (COCO default: 32)")
    ap.add_argument("--medium-thresh", type=float, default=96, help="side (px) under which an object is 'medium' (else 'large'; COCO default: 96)")
    ap.add_argument("--per-class", action="store_true", help="also print/save the small/medium/large breakdown per class")
    ap.add_argument("--splits", default="train,val", help="comma-separated splits to include (default: train,val -- excludes test)")
    ap.add_argument("--outdir", default=str(REPO_ROOT / "analysis" / "object_sizes"), help="where to save the CSVs/plots")
    ap.add_argument("--no-plot", action="store_true", help="skip the matplotlib PNGs (saved by default: a comparison across datasets + one per dataset train vs val)")
    args = ap.parse_args()

    datasets_dir = Path(args.datasets_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    wanted_splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    overall_rows, per_class_rows, per_split_rows = [], [], []

    for yaml_arg in args.yaml.split(","):
        yaml_path = Path(yaml_arg)
        if not yaml_path.is_absolute():
            yaml_path = REPO_ROOT / yaml_path
        dataset_name = yaml_path.stem
        if not yaml_path.exists():
            print(f"[skip] {yaml_path} introuvable")
            continue

        names, splits = load_dataset_yaml(yaml_path, datasets_dir, wanted_splits)
        if not splits:
            print(f"[skip] {dataset_name}: aucun split {'/'.join(wanted_splits)} trouvé sous {datasets_dir / '...'}")
            continue

        rows, n_missing_img, n_malformed = [], 0, 0
        for split, images_dir in splits.items():
            r, mi, ma = analyze_split(images_dir, split, names, args.small_thresh, args.medium_thresh, desc=f"{dataset_name}/{split}")
            rows += r
            n_missing_img += mi
            n_malformed += ma

        if n_missing_img or n_malformed:
            print(f"  [{dataset_name}] {n_missing_img} labels sans image associée, {n_malformed} lignes mal formées ignorées")

        overall_df, per_class_df, per_split_df = summarize(rows, dataset_name)
        overall_rows.append(overall_df)
        if per_class_df is not None:
            per_class_rows.append(per_class_df)
        if per_split_df is not None:
            per_split_rows.append(per_split_df)
        overall_df.round(2).to_csv(outdir / f"{dataset_name}_sizes.csv", index=False)

    if not overall_rows:
        print("Aucun dataset analysé.")
        return

    summary = pd.concat(overall_rows, ignore_index=True)
    summary_path = outdir / "summary.csv"
    summary.round(2).to_csv(summary_path, index=False)
    print("\n=== Résumé (taux d'objets petit/moyen/grand) ===")
    print(summary.round(1).to_string(index=False))
    print(f"\nSauvegardé: {summary_path}")

    per_split = pd.concat(per_split_rows, ignore_index=True) if per_split_rows else None
    if per_split is not None:
        per_split_path = outdir / "summary_per_split.csv"
        per_split.round(2).to_csv(per_split_path, index=False)
        print("\n=== Par split (train vs val) ===")
        print(per_split.round(1).to_string(index=False))
        print(f"Sauvegardé: {per_split_path}")

    if args.per_class and per_class_rows:
        per_class = pd.concat(per_class_rows, ignore_index=True)
        per_class_path = outdir / "summary_per_class.csv"
        per_class.round(2).to_csv(per_class_path, index=False)
        print("\n=== Par classe ===")
        print(per_class.round(1).to_string(index=False))
        print(f"Sauvegardé: {per_class_path}")

    if not args.no_plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colors = {"small": "#d62728", "medium": "#ff7f0e", "large": "#2ca02c"}

        def grouped_bar(ax, labels, pct_rows, bar_width=0.25):
            """One cluster of 3 side-by-side bars (small/medium/large) per label, % on top of each bar."""
            x = range(len(labels))
            for i, size in enumerate(("small", "medium", "large")):
                offset = (i - 1) * bar_width
                vals = [row[f"{size}_pct"] for row in pct_rows]
                xs = [xi + offset for xi in x]
                bars = ax.bar(xs, vals, width=bar_width, label=size, color=colors[size])
                ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8)
            ax.set_xticks(list(x))
            ax.set_xticklabels(labels, rotation=20, ha="right")
            ax.set_ylabel("% des instances")
            ax.set_ylim(0, 112)  # headroom so the top labels aren't clipped

        # 1) comparaison globale entre datasets (train+val combinés)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        grouped_bar(ax, summary["dataset"].tolist(), summary.to_dict("records"))
        ax.set_title("Répartition petit/moyen/grand par dataset (train+val)")
        ax.legend()
        fig.tight_layout()
        plot_path = outdir / "object_sizes_overall.png"
        fig.savefig(plot_path, dpi=150)
        print(f"Graphique sauvegardé: {plot_path}")

        # 2) un plot par dataset, train vs val
        if per_split is not None:
            for dataset_name, g in per_split.groupby("dataset"):
                g = g.set_index("split").reindex(wanted_splits).dropna(how="all")
                if g.empty:
                    continue
                fig, ax = plt.subplots(figsize=(5, 4.5))
                grouped_bar(ax, g.index.tolist(), g.to_dict("records"))
                ax.set_title(dataset_name)
                ax.legend()
                fig.tight_layout()
                per_ds_path = outdir / f"object_sizes_{dataset_name}.png"
                fig.savefig(per_ds_path, dpi=150)
                print(f"Graphique sauvegardé: {per_ds_path}")


if __name__ == "__main__":
    main()
