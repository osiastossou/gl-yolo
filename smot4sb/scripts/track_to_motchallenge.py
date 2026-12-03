#!/usr/bin/env python3
"""Run Ultralytics tracking over SMOT4SB video frames and write MOT-challenge predictions.

Scores a trained detector (e.g. Y11T) as a tracking-by-detection pipeline using
Ultralytics' built-in tracker (ByteTrack/BoT-SORT), in the exact text format TrackEval's
SO-HOTA scorer expects (https://github.com/IIM-TTIJ/TrackEval, `so_hota.py`), per the
MVA2025-SMOT4SB baseline's submission format:

    frame,track_id,bbox_left,bbox_top,bbox_w,bbox_h,conf,class_id(=1),visibility(=1)

One txt per video, plus (unless --no-eval-layout) the directory layout TrackEval's
run_smot4sb_challenge.py expects directly:
    <out-dir>/res/<subset>/<tracker-name>/data/<video_name>.txt

Ground truth is NOT produced here -- reuse the baseline repo's own converter for that:
    python scripts/oc_sort_ann_to_mot_ch.py -i .../annotations/val.json -o eval_inputs

Each video's frames are assumed to live under <videos-root>/<video_name>/<img-subdir>/*
(img-subdir defaults to "img1", the MOT-convention baseline uses per its seqinfo.ini) --
adjust --img-subdir if SMOT4SB's actual on-disk layout (once downloaded) differs; this is
the one assumption that needs checking against the real dataset.

Example:
    python track_to_motchallenge.py \
        --weights runs/Y11T-SMOT4SB/weights/best.pt \
        --videos-root ../MVA2025-SMOT4SB/OC_SORT/datasets/SMOT4SB/val \
        --subset val --tracker-name Y11T-bytetrack \
        --out-dir eval_inputs
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def track_one_video(model, frames_dir: Path, tracker: str, conf: float, iou: float, device) -> list[str]:
    frame_paths = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not frame_paths:
        print(f"[skip] aucune frame sous {frames_dir}")
        return []

    rows = []
    # persist=False (default): fresh tracker state per video -- track ids are per-sequence
    # in the MOT-challenge format, so state must NOT carry over between videos.
    results = model.track(
        source=[str(p) for p in frame_paths], tracker=tracker, conf=conf, iou=iou,
        device=device, stream=True, verbose=False, persist=False,
    )
    for frame_idx, r in enumerate(results, start=1):
        if r.boxes is None or r.boxes.id is None:
            continue
        xywh = r.boxes.xywh.cpu().numpy()  # center x,y,w,h (pixels)
        ids = r.boxes.id.int().cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        for (cx, cy, w, h), track_id, c in zip(xywh, ids, confs):
            left, top = cx - w / 2, cy - h / 2
            rows.append(f"{frame_idx},{int(track_id)},{left:.2f},{top:.2f},{w:.2f},{h:.2f},{c:.4f},1,1")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=str, required=True, help="Trained detector .pt (e.g. runs/Y11T-.../weights/best.pt)")
    parser.add_argument("--videos-root", type=str, required=True, help="Dir containing one subdir per video")
    parser.add_argument("--img-subdir", type=str, default="img1", help="Frames subdir inside each video dir (default: img1, MOT convention)")
    parser.add_argument("--subset", type=str, required=True, help="Subset name (val/pub_test/...), used in the output path")
    parser.add_argument("--tracker-name", type=str, default="Y11T-bytetrack", help="Name under res/<subset>/<tracker-name>/data/")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="eval_inputs")
    parser.add_argument("--no-eval-layout", action="store_true", help="Write flat <out-dir>/<video>.txt instead of TrackEval's res/<subset>/... layout")
    args = parser.parse_args()

    model = YOLO(args.weights)
    videos_root = Path(args.videos_root)
    video_dirs = sorted(p for p in videos_root.iterdir() if p.is_dir())
    if not video_dirs:
        raise SystemExit(f"Aucun dossier vidéo sous {videos_root}")

    if args.no_eval_layout:
        data_dir = Path(args.out_dir)
    else:
        data_dir = Path(args.out_dir) / "res" / args.subset / args.tracker_name / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    for video_dir in video_dirs:
        frames_dir = video_dir / args.img_subdir
        if not frames_dir.is_dir():
            frames_dir = video_dir  # fallback: frames directly in the video dir
        rows = track_one_video(model, frames_dir, args.tracker, args.conf, args.iou, args.device)
        out_path = data_dir / f"{video_dir.name}.txt"
        out_path.write_text("\n".join(rows))
        print(f"{video_dir.name}: {len(rows)} lignes -> {out_path}")

    print(f"\nTerminé. Prédictions sous {data_dir}")
    if not args.no_eval_layout:
        print(
            "Évalue avec :\n"
            f"  python TrackEval/scripts/run_smot4sb_challenge.py {args.out_dir} eval_outputs {args.subset} --metric-smot4sb"
        )


if __name__ == "__main__":
    main()
