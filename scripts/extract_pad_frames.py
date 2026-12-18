"""Extract face crops from the OCIM liveness (PAD) videos.

OCIM = OULU-NPU, CASIA-FASD, Replay-Attack (Idiap), MSU-MFSD: the standard
cross-dataset PAD benchmark (train on three, test on the fourth).

For each video: take N evenly spaced frames, detect faces with the same SCRFD
detector the API uses, keep the largest face, and save a square crop made by
`eidverify.crops.square_crop` (the same function the API will use).

Labels, attack types and splits come from each dataset's
metadata_sampled/manifests/sources.jsonl; MSU's split comes from its
train_sub_list.txt / test_sub_list.txt.

Output (outside the repo, never committed):
  <out>/<dataset>/<video_id>/f00012.jpg   crops
  <out>/<dataset>/<video_id>/_done.json   per-video records (makes reruns resume)
  <out>/<dataset>/index.csv               one row per crop
  <out>/<dataset>/videos.csv              one row per video, including misses

  uv run python scripts/extract_pad_frames.py --pad-root /path/to/face-pad \
      --out /path/to/eid-data/pad --datasets oulu casia-fasd idiap msu-mfsd
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from eidverify.crops import PAD_CROP_SCALE, PAD_CROP_SIZE, square_crop

DATASETS = ["oulu", "casia-fasd", "idiap", "msu-mfsd"]
INDEX_FIELDS = [
    "dataset", "video_id", "frame", "path", "label", "attack_type", "split", "subject",
    "det_score", "x1", "y1", "x2", "y2", "img_w", "img_h",
]  # fmt: skip
VIDEO_FIELDS = [
    "dataset", "video_id", "source", "label", "attack_type", "split", "subject",
    "n_frames", "sampled", "detected",
]  # fmt: skip


# --------------------------------------------------------------------------- labels


def _client(path: str) -> str:
    m = re.search(r"client(\d+)", path)
    if not m:
        raise ValueError(f"no client id in {path}")
    return str(int(m.group(1)))


def load_videos(pad_root: Path, dataset: str) -> list[dict]:
    """One dict per video: source path, label, attack type, split, subject."""
    root = pad_root / dataset
    rows = [json.loads(x) for x in open(root / "metadata_sampled/manifests/sources.jsonl")]
    msu_split = {}
    if dataset == "msu-mfsd":
        for split in ("train", "test"):
            for s in open(root / f"raw/{split}_sub_list.txt").read().split():
                msu_split[str(int(s))] = split

    videos = []
    for r in rows:
        route, rel = r["route"], r["source_relative_path"]
        parent = route["preserved_parent"][0] if route["preserved_parent"] else ""
        if dataset == "oulu":
            split = {"Train": "train", "Dev": "dev", "Test": "test"}[parent.split("_")[2]]
            subject = route["attributes"]["subject"]
        elif dataset == "casia-fasd":
            # Subject numbers restart in each release (train 1-20, test 1-30 are
            # different people), so the split is part of the subject id.
            m = re.fullmatch(r"(train|test)_release_(\d+)", parent)
            split, subject = m.group(1), f"{m.group(1)}_{m.group(2)}"
        elif dataset == "idiap":
            split = {"train": "train", "devel": "dev", "test": "test"}[route["attributes"]["split"]]
            subject = _client(rel)
        elif dataset == "msu-mfsd":
            subject = _client(rel)
            split = msu_split[subject]
        else:
            raise ValueError(dataset)
        label = "bonafide" if route["class_name"] == "real" else "attack"
        videos.append(
            {
                "dataset": dataset,
                # unique, filesystem-safe id: the source path without "raw/" and extension
                "video_id": re.sub(r"[^\w.-]", "_", rel.removeprefix("raw/").rsplit(".", 1)[0]),
                "source": str(root / rel),
                "label": label,
                "attack_type": route["attack_type"] or "",
                "split": split,
                "subject": subject,
            }
        )
    ids = [v["video_id"] for v in videos]
    assert len(set(ids)) == len(ids), f"{dataset}: duplicate video ids"
    return videos


# --------------------------------------------------------------------------- workers

_det = None
_cfg = None


def _init_worker(model_path: str, cfg: dict, worker_cpus: list[list[int]]) -> None:
    global _det, _cfg
    import multiprocessing as mp

    import onnxruntime as ort
    from insightface.model_zoo.scrfd import SCRFD

    # Pin each worker to its own CPUs so 16 workers x onnxruntime threads
    # do not fight over the same cores.
    ident = mp.current_process()._identity
    if ident and worker_cpus:
        os.sched_setaffinity(0, worker_cpus[(ident[0] - 1) % len(worker_cpus)])
    cv2.setNumThreads(1)
    so = ort.SessionOptions()
    so.intra_op_num_threads = cfg["threads"]
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    _det = SCRFD(model_file=model_path, session=sess)
    _det.prepare(-1, det_thresh=0.5, input_size=(640, 640))
    _cfg = cfg


def _process(video: dict) -> tuple[dict, list[dict]]:
    out_dir = Path(_cfg["out"]) / video["dataset"] / video["video_id"]
    done = out_dir / "_done.json"
    if done.exists():
        d = json.loads(done.read_text())
        return d["video"], d["frames"]

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video["source"])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    k = _cfg["frames"]
    # Evenly spaced frame centres; avoids the very first/last frames.
    idxs = sorted({int((i + 0.5) * n / k) for i in range(k)}) if n > 0 else []
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok:
            continue
        bboxes, _ = _det.detect(img, input_size=(640, 640))
        if len(bboxes) == 0:
            continue
        areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
        b = bboxes[int(np.argmax(areas))]
        crop = square_crop(img, b, _cfg["scale"], _cfg["size"])
        name = f"f{idx:05d}.jpg"
        cv2.imwrite(str(out_dir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        h, w = img.shape[:2]
        frames.append(
            {
                **{f: video[f] for f in ("dataset", "video_id", "label", "attack_type")},
                **{f: video[f] for f in ("split", "subject")},
                "frame": idx,
                "path": f"{video['dataset']}/{video['video_id']}/{name}",
                "det_score": round(float(b[4]), 4),
                **{
                    k: round(float(v), 1)
                    for k, v in zip(("x1", "y1", "x2", "y2"), b[:4], strict=True)
                },
                "img_w": w,
                "img_h": h,
            }
        )
    cap.release()
    vrow = {**video, "n_frames": n, "sampled": len(idxs), "detected": len(frames)}
    done.write_text(json.dumps({"video": vrow, "frames": frames}))
    return vrow, frames


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pad-root", required=True, help="folder holding oulu/, casia-fasd/, ...")
    ap.add_argument("--out", required=True, help="output folder (outside the repo)")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--frames", type=int, default=10, help="frames sampled per video")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2, help="onnxruntime threads per worker")
    ap.add_argument("--scale", type=float, default=PAD_CROP_SCALE)
    ap.add_argument("--size", type=int, default=PAD_CROP_SIZE)
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (testing)")
    ap.add_argument("--model", default="~/.insightface/models/buffalo_l/det_10g.onnx")
    args = ap.parse_args()

    model = os.path.expanduser(args.model)
    if not os.path.exists(model):
        sys.exit(f"detector not found: {model} (start the API once to download buffalo_l)")
    cpus = sorted(os.sched_getaffinity(0))
    worker_cpus = [cpus[i : i + args.threads] for i in range(0, len(cpus), args.threads)]
    cfg = {k: getattr(args, k) for k in ("out", "frames", "scale", "size", "threads")}

    for ds in args.datasets:
        videos = load_videos(Path(args.pad_root), ds)
        if args.limit:
            videos = videos[: args.limit]
        print(f"== {ds}: {len(videos)} videos", flush=True)
        t0, vrows, frows = time.time(), [], []
        with Pool(args.workers, _init_worker, (model, cfg, worker_cpus)) as pool:
            for i, (v, f) in enumerate(pool.imap_unordered(_process, videos, chunksize=2), 1):
                vrows.append(v)
                frows.extend(f)
                if i % 100 == 0 or i == len(videos):
                    rate = i / (time.time() - t0)
                    eta = (len(videos) - i) / rate / 60
                    msg = f"  {i}/{len(videos)}  {rate:.1f} videos/s  eta {eta:.1f} min"
                    print(msg, flush=True)

        ds_out = Path(args.out) / ds
        vrows.sort(key=lambda r: r["video_id"])
        frows.sort(key=lambda r: (r["video_id"], r["frame"]))
        for name, fields, rows in (
            ("videos.csv", VIDEO_FIELDS, vrows),
            ("index.csv", INDEX_FIELDS, frows),
        ):
            with open(ds_out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
        missed = sum(1 for v in vrows if v["detected"] == 0)
        sampled = sum(v["sampled"] for v in vrows)
        print(
            f"  done: {len(frows)} crops from {sampled} sampled frames "
            f"({len(frows) / max(sampled, 1):.1%} with a face); "
            f"{missed} videos with no face at all; {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
