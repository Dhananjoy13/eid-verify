# Experiments

Every run, failures included. Newest first. Numbers come from the files in `results/`.

---

## 001 · Face match baseline: InsightFace buffalo_l on LFW + DigiFace-1M

**Date:** 2026-12-17
**Script:** `scripts/eval_lfw.py` · **Output:** `results/face_match/`
**Model:** buffalo_l (SCRFD-10G detector, ArcFace R50 trained on WebFace600K), ONNX, CPU. No training.

**Data**
- LFW, 112×112 aligned, standard 6,000 pairs (3,000 genuine / 3,000 impostor, 10 folds). Real web photos.
- DigiFace-1M, 20,000 random identities, one random image each → 199,990,000 impostor pairs. Synthetic.
  Needed because 3,000 LFW impostors cannot measure FMR below ~1e-3.

**Results**

| | Value |
|---|---|
| LFW EER | 0.30% (summary only) |
| LFW FNMR @ FMR 1e-3, 10-fold (threshold set on 9 folds, measured on the 10th) | 0.33% ± 0.47% |
| LFW genuine score, mean / 1st percentile | 0.672 / 0.391 |
| LFW impostor score, mean / max | 0.004 / 0.253 |

Thresholds set on DigiFace impostors, applied to LFW genuine pairs:

| Target FMR (DigiFace) | Threshold | LFW FNMR | LFW FMR |
|---|---|---|---|
| 1e-2 | 0.302 | 0.50% | 0 / 3,000 |
| 1e-3 | 0.375 | 0.83% | 0 / 3,000 |
| **1e-4** | **0.438** | **2.03%** | 0 / 3,000 |
| 1e-5 | 0.495 | 4.77% | 0 / 3,000 |

**Decision:** `configs/thresholds.yaml` → `face_match: 0.438` (FMR 1e-4).

**Observations**
- DigiFace impostors score higher than real LFW impostors (mean cosine ≈ 0.10 vs 0.00): synthetic faces
  share a rendering style, so the model sees them as more alike. Thresholds set on them are therefore
  *conservative* (higher than real-impostor thresholds would be). The real-data FMR at 0.438 is
  probably below 1e-4, but this run cannot prove it: that needs ~10⁵+ real impostor pairs with identity
  labels (BUPT-BalancedFace, week 6).
- LFW is web photos of celebrities. Selfie-vs-ID-document pairs are harder: the ID photo is older,
  printed, laminated and re-photographed. Expect a higher FNMR in deployment than the 2.0% here.
- LFW overlaps with the identities in most face-recognition training sets, so it flatters every
  model. Treat it as a sanity check, not as evidence of deployed accuracy.

**Engineering notes**
- Throughput: LFW ~165 img/s (CPU onnxruntime, 16 reader threads); DigiFace ~67–228 img/s,
  limited by reads from the SMB share (one folder per identity, cold).
- First run was killed and restarted in tmux (laptop disconnect); embeddings are cached outside the repo.

**End-to-end check:** `docker compose up`, then an LFW genuine pair (padded to 524×524) gave face_match 0.686 →
accept; an LFW impostor pair gave 0.093 → reject (`FACE_MISMATCH`). ~53 ms per request on the server CPU
(PAD and MAD still stubs).
