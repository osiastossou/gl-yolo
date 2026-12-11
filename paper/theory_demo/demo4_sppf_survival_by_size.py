"""Demonstration 4: how much of a small object's signal survives SPPF's
pooling cascade, on real trained features, broken down by COCO object-size
bucket -- and how a smooth (LogSumExp) pooling cascade compares.

Extends demo2_pooling_bottleneck.py's gradient-based argument (computed on
a random tensor) with a measurement grounded in real data: a real trained
checkpoint's actual P5 features, at the actual grid cell every validation
ground-truth box falls on, for every image in a dataset split.

For each ground-truth box, let its feature-grid footprint be the set of
feature cells its bounding box covers (one cell for most small objects,
several for medium/large ones) -- "survival" means the box's own signal
wins somewhere *inside this footprint*, not necessarily at one fixed pixel;
a large object has several internally-correlated cells to fall back on if
its peak cell loses out, a small one (1 cell) does not. Concretely, at
the box's own query cell (gy, gx) (its footprint's center):
  - hard survival at cascade depth d in {1, 2, 3} (windows 5, 9, 13): does
    the output of d cascaded real MaxPool2d(k=5, stride=1, padding=2)
    stages at (gy, gx) equal the *pre-pooling* value at ANY cell inside
    the box's footprint (not just (gy, gx) itself)? (1.0 = the winning
    value came from inside the box, 0.0 = it was overwritten by a cell
    outside the box, averaged over channels.)
  - soft retention, for several LogSumExpPool2d temperatures tau, at
    cascade depth 1 only (composing softmax weight across further stages
    would require tracking cross-stage attribution, which this script does
    not attempt): the total softmax weight mass that (gy, gx)'s own k=5
    window assigns to cells inside the box's footprint (vs. outside).

Results are grouped by COCO area thresholds (small < 32^2 px, medium
32^2-96^2 px, large > 96^2 px, computed in *original* image pixels before
letterboxing) -- the same convention already used in chapter 1 of the
thesis.

No training involved: this only runs forward passes of an already-trained
checkpoint.

Usage:
    python demo4_sppf_survival_by_size.py \
        --weights /path/to/plain_yolo11_with_sppf/best.pt \
        --images /path/to/images/val --labels /path/to/labels/val \
        --imgsz 1280 --max-images 200
"""

import argparse
import glob
import os

import torch
import torch.nn.functional as F

from ultralytics.nn.modules import LogSumExpPool2d

TAUS = (0.5, 1.0, 2.0)
SMALL_AREA, LARGE_AREA = 32 * 32, 96 * 96


def letterbox_point(x: float, y: float, w0: int, h0: int, s: int) -> tuple[float, float]:
    """Map a point from original (w0, h0) image pixels to letterboxed (s, s) pixels."""
    r = min(s / h0, s / w0)
    dw, dh = (s - w0 * r) / 2, (s - h0 * r) / 2
    return x * r + dw, y * r + dh


def letterbox_image(img: torch.Tensor, s: int) -> torch.Tensor:
    """Resize+pad a (3, H0, W0) float tensor in [0, 1] to (3, s, s), 114/255 gray padding."""
    _, h0, w0 = img.shape
    r = min(s / h0, s / w0)
    nh, nw = round(h0 * r), round(w0 * r)
    resized = F.interpolate(img.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False)[0]
    dh, dw = s - nh, s - nw
    top, left = dh // 2, dw // 2
    out = torch.full((3, s, s), 114 / 255)
    out[:, top : top + nh, left : left + nw] = resized
    return out


def load_labels(label_path: str, fmt: str = "yolo") -> list[tuple[float, float, float, float]]:
    """Read a label file; returns a list of normalized (x1, y1, x2, y2) axis-aligned corners.

    fmt="yolo": standard 5-value "class xc yc w h" detect labels.
    fmt="dota": 9-value "class x1 y1 x2 y2 x3 y3 x4 y4" OBB polygon labels; the axis-aligned
        footprint is the (min, max) extent of the 4 corners, the same convention already used
        by demo1_stride_coverage.py for DOTA instance sizes.
    """
    if not os.path.exists(label_path):
        return []
    boxes = []
    with open(label_path) as f:
        for line in f:
            parts = line.split()
            if fmt == "dota":
                if len(parts) < 9:
                    continue
                coords = list(map(float, parts[1:9]))
                xs, ys = coords[0::2], coords[1::2]
                boxes.append((min(xs), min(ys), max(xs), max(ys)))
            else:
                if len(parts) < 5:
                    continue
                xc, yc, w, h = map(float, parts[1:5])
                boxes.append((xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
    return boxes


def size_bucket(area_px: float) -> str:
    if area_px < SMALL_AREA:
        return "small"
    if area_px < LARGE_AREA:
        return "medium"
    return "large"


@torch.no_grad()
def main(
    weights: str, images_dir: str, labels_dir: str, imgsz: int, max_images: int, label_format: str = "yolo"
) -> None:
    from PIL import Image

    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model = (ckpt.get("model") or ckpt["ema"]).float().eval()
    sppf_idx = next(i for i, m in enumerate(model.model) if m.__class__.__name__ == "SPPF")
    sppf = model.model[sppf_idx]
    k, p = sppf.m.kernel_size, sppf.m.padding

    captured = {}

    def hook(_module, inputs, _output):
        captured["x"] = inputs[0]

    sppf.register_forward_hook(hook)

    soft_pools = {tau: LogSumExpPool2d(kernel_size=k, stride=1, padding=p, tau=tau) for tau in TAUS}

    # accumulators[bucket][metric] -> list of per-object values
    accumulators: dict[str, dict[str, list[float]]] = {
        b: {**{f"hard_d{d}": [] for d in (1, 2, 3)}, **{f"soft_tau{t}": [] for t in TAUS}}
        for b in ("small", "medium", "large")
    }

    image_paths = sorted(glob.glob(os.path.join(images_dir, "*.jpg")))[:max_images]
    print(f"Running on {len(image_paths)} images from {images_dir}")

    for n_img, img_path in enumerate(image_paths):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(labels_dir, stem + ".txt")
        boxes = load_labels(label_path, fmt=label_format)
        if not boxes:
            continue

        pil = Image.open(img_path).convert("RGB")
        w0, h0 = pil.size
        img_t = torch.from_numpy(__import__("numpy").array(pil)).permute(2, 0, 1).float() / 255.0
        lb = letterbox_image(img_t, imgsz).unsqueeze(0)

        model(lb)  # populates `captured["x"]` via the hook
        x0 = sppf.cv1(captured["x"])  # (1, C, Hf, Wf): this is what actually gets pooled
        _, _, hf, wf = x0.shape

        hard_stages = [x0]
        for _ in range(3):
            hard_stages.append(sppf.m(hard_stages[-1]))

        # full per-window softmax weights at stage 1, one map per tau: (1, C, 5, 5, hf, wf)
        window_weights = {tau: soft_pools[tau].window_weights(x0) for tau in TAUS}
        k = sppf.m.kernel_size

        for x1n, y1n, x2n, y2n in boxes:
            area_px = ((x2n - x1n) * w0) * ((y2n - y1n) * h0)
            bucket = size_bucket(area_px)

            # footprint = the feature-grid cells the box itself covers
            x1o, y1o = x1n * w0, y1n * h0
            x2o, y2o = x2n * w0, y2n * h0
            px1, py1 = letterbox_point(x1o, y1o, w0, h0, imgsz)
            px2, py2 = letterbox_point(x2o, y2o, w0, h0, imgsz)
            gx0 = min(max(int(px1 / imgsz * wf), 0), wf - 1)
            gy0 = min(max(int(py1 / imgsz * hf), 0), hf - 1)
            gx1 = min(max(int(px2 / imgsz * wf), 0), wf - 1)
            gy1 = min(max(int(py2 / imgsz * hf), 0), hf - 1)
            gx, gy = (gx0 + gx1) // 2, (gy0 + gy1) // 2  # query cell: footprint center

            footprint_vals = x0[0, :, gy0 : gy1 + 1, gx0 : gx1 + 1].reshape(x0.shape[1], -1)  # (C, N)
            for d in (1, 2, 3):
                query_val = hard_stages[d][0, :, gy, gx].unsqueeze(1)  # (C, 1)
                came_from_inside = ((footprint_vals - query_val).abs() < 1e-5).any(dim=1)  # (C,)
                accumulators[bucket][f"hard_d{d}"].append(came_from_inside.float().mean().item())

            for tau in TAUS:
                w = window_weights[tau][0, :, :, :, gy, gx]  # (C, k, k): weights over gy,gx's own window
                inside_mass = 0.0
                for dy in range(k):
                    for dx in range(k):
                        yy, xx = gy + dy - k // 2, gx + dx - k // 2
                        if gy0 <= yy <= gy1 and gx0 <= xx <= gx1:
                            inside_mass = inside_mass + w[:, dy, dx]
                accumulators[bucket][f"soft_tau{tau}"].append(
                    inside_mass.mean().item() if torch.is_tensor(inside_mass) else inside_mass
                )

        if (n_img + 1) % 50 == 0:
            print(f"  ...{n_img + 1} images processed")

    print("\n=== Survival / retention by object-size bucket ===")
    header = ["bucket", "n_obj"] + [f"hard_d{d}" for d in (1, 2, 3)]
    header += [f"soft_tau{t}" for t in TAUS]
    print(" | ".join(header))
    for bucket in ("small", "medium", "large"):
        acc = accumulators[bucket]
        n_obj = len(acc["hard_d1"])
        if n_obj == 0:
            print(f"{bucket}: no objects in this split")
            continue
        row = [bucket, str(n_obj)]
        for d in (1, 2, 3):
            row.append(f"{sum(acc[f'hard_d{d}']) / n_obj:.4f}")
        for t in TAUS:
            row.append(f"{sum(acc[f'soft_tau{t}']) / n_obj:.4f}")
        print(" | ".join(row))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs-vincent/Y11-VD1280/weights/best.pt")
    ap.add_argument("--images", default="datasets/VisDrone/images/val")
    ap.add_argument("--labels", default="datasets/VisDrone/labels/val")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--max-images", type=int, default=200)
    ap.add_argument("--label-format", choices=["yolo", "dota"], default="yolo")
    args = ap.parse_args()
    main(args.weights, args.images, args.labels, args.imgsz, args.max_images, args.label_format)
