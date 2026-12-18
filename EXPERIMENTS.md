# Experiments

Every run, failures included. Newest first. Numbers come from the files in `results/`.

---

## 003 · PAD data preparation: OCIM face crops

**Date:** 2026-12-18 · **Script:** `scripts/extract_pad_frames.py` (crops stay on the server)

| Dataset | Videos | Crops | Frames with a face | Videos with no face |
|---|---|---|---|---|
| OULU-NPU | 4,950 | 49,499 | 100.0% | 0 |
| CASIA-FASD | 600 | 5,948 | 99.1% | 4 |
| Replay-Attack | 1,200 | 11,998 | 100.0% | 0 |
| MSU-MFSD | 280 | 2,800 | 100.0% | 0 |

- 10 frames per video, SCRFD detector at 640×640, crop = 2× face box → 320×320. ~10 min on 16 CPU workers.
- Split and subject counts match the official protocols (e.g. OULU 20/15/20 subjects, Replay-Attack 360/360/480 videos).
- **Misses:** 6 CASIA high-resolution (HR) videos lose some or all frames, 5 of them attacks; 4 have no face
  at all and drop out. Too few to change results; noted because a detector miss on an attack is
  effectively a "reject" in the API (`retry`), not a PAD decision.
- Not used: the crops already on the share (`processed/faces`), made by a different detector and
  margin. Training and deployment must use the same crop.

---

## 002 · Face match failure review: the 61 LFW genuine pairs rejected at 0.438

**Date:** 2026-12-18 · **Output:** `results/face_match/lfw_failures.csv` (pair index, score, cause)
**Method:** visual review of every genuine pair scoring below the deployed threshold, one main cause
each. Contact sheets stay on the server (LFW has no formal licence; no face images in the repo).

| Cause | Pairs | Share | Avoidable at capture? |
|---|---|---|---|
| Sunglasses or tinted glasses | 17 | 28% | Yes: quality check, ask to remove |
| Pose or extreme expression | 12 | 20% | Yes: frontal, neutral selfie guidance |
| Hat, cap or headwear | 8 | 13% | Yes |
| Blur or low resolution | 7 | 11% | Yes: sharpness check |
| Age gap between photos | 6 | 10% | **No**: ID photos can be 10 years old |
| Hand or object over face | 5 | 8% | Yes |
| Possible LFW label error | 4 | 7% | n/a: scores 0.004–0.028, look like different people |
| Bad crop (second face in crop) | 2 | 3% | n/a: LFW pre-alignment artefact |

**Findings**
- About **80% of rejections are capture conditions** (glasses, pose, headwear, blur, occlusion) that a
  real onboarding app controls. The ID side is a frontal, neutral passport-style photo, so in deployment
  these mostly reduce to the *selfie* side.
- → Add a **selfie quality check** that returns `retry` (with the cause) before face match, instead of a
  `FACE_MISMATCH` reject. Turns ~4 in 5 false rejections into a fixable retry.
- **Age gap is the failure that matters for ID checks**, and LFW barely tests it (6 pairs). Needs an
  age-gap evaluation before claiming anything about real ID photos.
- 4 pairs (scores ≤ 0.03, impostor level) look like different people; LFW is known to contain label
  errors. Not removed from the metrics, to keep the standard protocol comparable.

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
