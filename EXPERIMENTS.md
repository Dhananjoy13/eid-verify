# Experiments

Every run, failures included. Newest first. Numbers come from the files in `results/`.

---

## 004 · Liveness (PAD) baseline: EfficientNet-B0, OCIM leave-one-out

**Date:** 2026-12-18 · **Scripts:** `scripts/train_pad.py`, `scripts/summarize_pad.py`
**Output:** `results/pad/ocim_summary.{md,json}` (weights and scores stay on the server)

**Setup.** ImageNet EfficientNet-B0 (timm), one logit = P(bona fide). Train on the train splits of three
datasets, batches balanced over (dataset, label); 2,000 steps × 128, AdamW 3e-4, cosine, bf16, ~2 min per
run on the H200. Checkpoint **and threshold** (source EER point) chosen on the source datasets' dev splits;
the held-out dataset is used only for the final test. Video score = mean of 10 frame scores. 3 seeds.

**Results** (held-out dataset, all its videos, mean ± std over 3 seeds, %):

| Protocol | HTER | APCER | BPCER | worst attack APCER | AUC | BPCER@APCER10 | oracle EER | source-val HTER |
|---|---|---|---|---|---|---|---|---|
| OCI→M | 15.1 ± 1.3 | 4.4 ± 2.0 | 25.7 ± 4.2 | 10.0 ± 3.1 | 95.9 ± 1.1 | 11.9 ± 3.7 | 10.9 ± 1.4 | 0.4 |
| OMI→C | 25.1 ± 2.2 | 26.7 ± 11.2 | 23.5 ± 8.7 | 39.3 ± 16.4 | 83.9 ± 2.0 | 40.7 ± 4.5 | 23.1 ± 2.7 | 0.6 |
| OCM→I | 29.8 ± 5.3 | 1.5 ± 0.6 | 58.2 ± 11.2 | 2.5 ± 1.0 | 88.4 ± 1.9 | 31.5 ± 2.5 | 20.7 ± 1.6 | 0.9 |
| ICM→O | 28.1 ± 0.8 | 47.7 ± 1.9 | 8.6 ± 3.4 | 65.8 ± 1.2 | 83.3 ± 2.2 | 48.6 ± 5.4 | 24.8 ± 2.1 | 0.4 |

**Published reference points** (HTER / AUC %, as reported in the papers' OCIM tables):
MADDG (CVPR 2019) M 17.7/88.1, C 24.5/84.5, I 22.2/85.0, O 28.0/80.0;
SSDG-M (CVPR 2020) M 16.7/90.5, C 23.1/85.5, I 18.2/94.6, O 25.2/81.8.
Comparison is approximate: frame sampling, face crops and threshold rules differ between papers.

**Findings**
1. **The cross-dataset drop is the result.** Source validation HTER is 0.4–0.9%; on an unseen dataset it is
   15–30%. A PAD number measured on the training distribution says almost nothing about deployment.
2. **Ranking transfers better than the threshold.** On AUC (threshold-free) this plain baseline matches or
   beats MADDG/SSDG-M on M, O and C. The error comes mostly from the operating point:
   - OCM→I: 58% of real Replay-Attack faces rejected (APCER only 1.5%). Its 320×240 webcam bona fide
     look "attack-like" to a model trained on sharper cameras.
   - ICM→O: 48% of OULU attacks accepted (BPCER 8.6%). OULU's high-quality phone prints/replays look
     "live" to a model trained on older, low-quality attacks.
   The score scale shifts with camera quality, in opposite directions for different targets.
3. **Why the threshold is fragile:** source validation is almost perfectly separated, so the EER threshold
   sits anywhere in a wide gap (0.01–0.48 across seeds). Over-confident scores, not a bug.
4. **Worst attack species:** OULU print_2 65.8% APCER, CASIA cut photo 38%. ISO 30107-3 asks for the worst
   species, and the averages hide it.
5. **Seed variance is large** (OMI→C APCER ± 11%): single-seed PAD results should not be trusted.

**Next:** bona-fide-only calibration on the target camera (realistic: genuine selfies are cheap to collect,
attacks are not), score calibration (temperature / label smoothing), more diverse training data
(CelebA-Spoof), and tests on unseen attack types (SiW-Mv2).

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
