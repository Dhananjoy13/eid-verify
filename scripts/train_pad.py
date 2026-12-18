"""Train and evaluate a liveness (PAD) model on the OCIM leave-one-out protocol.

Train on three of OULU-NPU (O), CASIA-FASD (C), Replay-Attack (I), MSU-MFSD (M);
test on the fourth, which the model never sees during training or tuning.

  * Model: EfficientNet-B0 (ImageNet weights, timm), one logit = P(bona fide).
  * Train: the 'train' splits of the three source datasets. Batches are balanced
    over (dataset, label) so OULU (70% of all crops) and attacks (80%) don't dominate.
  * Validation: the source datasets' 'dev' split ('test' where there is no dev).
    Used for checkpoint selection AND the decision threshold (source EER point).
    The target dataset is never used to choose anything.
  * Test: every video of the target dataset. Video score = mean of its frame scores.

Metrics (ISO/IEC 30107-3): APCER (attacks accepted), BPCER (bona fide rejected),
HTER = (APCER + BPCER) / 2, all at the source-chosen threshold; plus AUC and
BPCER at APCER = 10% / 1%. Many papers report HTER at the target's own EER point
(an oracle threshold); that is reported too, labelled `eer_oracle`.

Inputs are the crops from scripts/extract_pad_frames.py.

  uv run python scripts/train_pad.py --data /path/to/eid-data/pad --target msu-mfsd --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.io import ImageReadMode, decode_jpeg, read_file
from torchvision.transforms import v2

from eidverify.metrics import (
    equal_error_rate,
    false_accept_rate,
    false_reject_rate,
    frr_at_far,
)

DATASETS = ["oulu", "casia-fasd", "idiap", "msu-mfsd"]
LETTER = {"oulu": "O", "casia-fasd": "C", "idiap": "I", "msu-mfsd": "M"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- data


def load_index(root: Path, dataset: str) -> pd.DataFrame:
    df = pd.read_csv(root / dataset / "index.csv", dtype={"subject": str})
    df["attack_type"] = df["attack_type"].fillna("")
    return df


class Crops(Dataset):
    def __init__(self, df: pd.DataFrame, root: Path, tf):
        self.paths = [str(root / p) for p in df["path"]]
        self.y = (df["label"] == "bonafide").to_numpy(np.float32)
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        img = decode_jpeg(read_file(self.paths[i]), mode=ImageReadMode.RGB)
        return self.tf(img), self.y[i]


def _one_thread(_worker_id: int) -> None:
    # Each loader worker is its own process; without this, 28 workers x 32
    # torch threads fight over the CPU and loading runs ~3x slower.
    torch.set_num_threads(1)


def transforms(size: int):
    to_float = v2.ToDtype(torch.float32, scale=True)
    norm = v2.Normalize(MEAN, STD)
    train = v2.Compose(
        [
            v2.RandomResizedCrop(size, scale=(0.5, 1.0), ratio=(0.9, 1.1), antialias=True),
            v2.RandomHorizontalFlip(),
            to_float,
            # No hue jitter: slow, and colour casts are a real print/screen cue.
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            norm,
        ]
    )
    # Eval sees the whole crop, the same framing the API will use.
    test = v2.Compose([v2.Resize(size, antialias=True), to_float, norm])
    return train, test


# --------------------------------------------------------------------------- metrics


def video_scores(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("video_id", sort=False)
        .agg(
            score=("score", "mean"),
            label=("label", "first"),
            attack_type=("attack_type", "first"),
            split=("split", "first"),
        )
        .reset_index()
    )


def pad_metrics(d: pd.DataFrame, thr: float) -> dict:
    pos = d.loc[d.label == "bonafide", "score"].to_numpy()
    neg = d.loc[d.label == "attack", "score"].to_numpy()
    apcer, bpcer = false_accept_rate(neg, thr), false_reject_rate(pos, thr)
    eer, _ = equal_error_rate(pos, neg)
    by_type = {
        t: false_accept_rate(g["score"].to_numpy(), thr)
        for t, g in d[d.label == "attack"].groupby("attack_type")
    }
    return {
        "n_bonafide": int(pos.size),
        "n_attack": int(neg.size),
        "auc": float(roc_auc_score(d.label == "bonafide", d.score)),
        "apcer": apcer,
        "bpcer": bpcer,
        "hter": (apcer + bpcer) / 2,
        # ISO 30107-3: report the worst attack type, not only the average
        "apcer_by_type": by_type,
        "apcer_max_type": max(by_type.values()) if by_type else None,
        "bpcer_at_apcer_10": frr_at_far(pos, neg, 0.10)[0],
        "bpcer_at_apcer_1": frr_at_far(pos, neg, 0.01)[0],
        "eer_oracle": eer,
    }


# --------------------------------------------------------------------------- train


@torch.no_grad()
def predict(model, df, root, tf, args) -> pd.DataFrame:
    loader = DataLoader(
        Crops(df, root, tf),
        batch_size=512,
        num_workers=args.workers,
        pin_memory=True,
        worker_init_fn=_one_thread,
    )
    model.eval()
    out = []
    for x, _ in loader:
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(x).float().squeeze(1)).cpu())
    model.train()
    df = df.copy()
    df["score"] = torch.cat(out).numpy()
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", required=True, help="output folder of extract_pad_frames.py")
    ap.add_argument("--target", required=True, choices=DATASETS, help="held-out dataset")
    ap.add_argument("--out", default="runs/pad")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--model", default="efficientnet_b0")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    root = Path(args.data)
    sources = [d for d in DATASETS if d != args.target]
    name = "".join(LETTER[s] for s in sources) + "->" + LETTER[args.target]
    run = Path(args.out) / f"{args.target}_s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "train.log", "w")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    src = pd.concat([load_index(root, s) for s in sources], ignore_index=True)
    train_df = src[src.split == "train"].reset_index(drop=True)
    has_dev = set(src.loc[src.split == "dev", "dataset"])
    val_df = src[
        (src.split == "dev") | ((src.split == "test") & ~src.dataset.isin(has_dev))
    ].reset_index(drop=True)
    test_df = load_index(root, args.target)
    assert not set(train_df.subject + train_df.dataset) & set(val_df.subject + val_df.dataset)
    say(f"{name}  seed={args.seed}  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")

    tf_train, tf_test = transforms(args.size)
    # Balance batches over (dataset, label): each of the 6 groups gets equal weight.
    group = train_df.dataset + "/" + train_df.label
    w = 1.0 / group.map(group.value_counts()).to_numpy()
    sampler = WeightedRandomSampler(
        torch.as_tensor(w, dtype=torch.double),
        num_samples=args.steps * args.batch,
        replacement=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    loader = DataLoader(
        Crops(train_df, root, tf_train),
        batch_size=args.batch,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        worker_init_fn=_one_thread,
        drop_last=True,
        persistent_workers=True,
    )

    model = timm.create_model(args.model, pretrained=True, num_classes=1, drop_rate=0.2)
    model = model.cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))
        ),
    )

    best = {"auc": -1.0}
    t0 = time.time()
    model.train()
    for step, (x, y) in enumerate(loader, 1):
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        y = y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(x).float().squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logit, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            v = video_scores(predict(model, val_df, root, tf_test, args))
            auc = float(roc_auc_score(v.label == "bonafide", v.score))
            _, thr = equal_error_rate(
                v.loc[v.label == "bonafide", "score"], v.loc[v.label == "attack", "score"]
            )
            m = pad_metrics(v, thr)
            say(
                f"step {step:5d}  loss {loss.item():.4f}  val auc {auc:.4f}  "
                f"val hter {m['hter']:.4f}  {(step * args.batch) / (time.time() - t0):.0f} img/s"
            )
            if auc > best["auc"]:
                best = {"auc": auc, "step": step, "threshold": float(thr), "val": m}
                torch.save(model.state_dict(), run / "best.pt")
        if step >= args.steps:
            break

    # ---- test on the held-out dataset, threshold fixed from source validation
    model.load_state_dict(torch.load(run / "best.pt", map_location="cuda"))
    frames = predict(model, test_df, root, tf_test, args)
    frames[["video_id", "frame", "label", "attack_type", "split", "score"]].to_csv(
        run / "scores_target_frames.csv", index=False
    )
    videos = video_scores(frames)
    thr = best["threshold"]
    report = {
        "protocol": name,
        "target": args.target,
        "sources": sources,
        "seed": args.seed,
        "model": args.model,
        "steps": args.steps,
        "best_step": best["step"],
        "threshold_source_eer": thr,
        "val_video": best["val"],
        "target_video": pad_metrics(videos, thr),
        "target_frame": pad_metrics(frames, thr),
        "target_video_test_split": pad_metrics(videos[videos.split == "test"], thr),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (run / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    t = report["target_video"]
    say(
        f"TEST {name}: AUC {t['auc']:.4f}  HTER {t['hter']:.4f} "
        f"(APCER {t['apcer']:.4f}, BPCER {t['bpcer']:.4f})  oracle EER {t['eer_oracle']:.4f}"
    )


if __name__ == "__main__":
    main()
