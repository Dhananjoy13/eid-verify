# eid-verify

[![CI](https://github.com/Dhananjoy13/eid-verify/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhananjoy13/eid-verify/actions/workflows/ci.yml)

A web service that decides whether a remote identity check passes: the onboarding check a bank or
eID issuer runs when someone opens an account from a phone.

**Input:** a photo of an ID document and a selfie. **Output:** a decision, the reasons, the scores
behind it, and an audit record.

| Check | Question | Model | Status |
|---|---|---|---|
| Face match | Same person in the selfie and the ID photo? | InsightFace buffalo_l (ArcFace R50) | ✅ working, threshold measured |
| Liveness (PAD) | Live face, or a print/screen? | EfficientNet-B0 | 🧪 trained and benchmarked cross-dataset; API still uses a stub |
| Morph detection (MAD) | Is the ID photo blended from two faces? | EfficientNet-B0 | 🚧 stub |

Stubbed checks name themselves `"stub"` in every response, so a stubbed decision can't be mistaken
for a real one.

## Run it

```bash
docker compose up --build
curl -F id_image=@id.jpg -F selfie=@selfie.jpg localhost:8000/verify
```

```json
{
  "decision": "reject",
  "reasons": ["FACE_MISMATCH"],
  "scores": {"face_match": 0.0934, "liveness": 1.0, "morph": 0.0},
  "thresholds": {"face_match": 0.438, "liveness": 0.5, "morph": 0.5},
  "models": {"face_match": "insightface-buffalo_l", "liveness": "stub", "morph": "stub"},
  "audit_id": "2026-12-17T20:06:03Z-0291027d"
}
```

Decisions are `accept`, `reject` (a check failed) or `retry` (no face found, or more than one face
in the selfie). The first start downloads the InsightFace model pack (~280 MB) into a Docker volume.

Without Docker: `uv sync && uv run eidverify`.

## Face match: measured error rates

| | FNMR (genuine pairs rejected) |
|---|---|
| LFW, threshold at FMR 1e-3 (10-fold) | 0.33% |
| LFW, deployed threshold 0.438 (FMR 1e-4 on 2×10⁸ DigiFace impostor pairs) | 2.0% |

![DET curve](results/face_match/det_curve.png)

LFW is web photos; selfie-vs-ID pairs are harder, so expect a higher FNMR in practice. Full
details, caveats and every run are in [EXPERIMENTS.md](EXPERIMENTS.md).

## Liveness: cross-dataset results

Trained on three of OULU-NPU, CASIA-FASD, Replay-Attack and MSU-MFSD, tested on the fourth (never seen in
training or tuning). Threshold chosen on the training datasets only. Mean over 3 seeds, video level.

| Unseen dataset | AUC | HTER | Same-dataset validation HTER |
|---|---|---|---|
| MSU-MFSD | 95.9% | 15.1% | 0.4% |
| CASIA-FASD | 83.9% | 25.1% | 0.6% |
| Replay-Attack | 88.4% | 29.8% | 0.9% |
| OULU-NPU | 83.3% | 28.1% | 0.4% |

Under 1% error on familiar data becomes 15–30% on an unseen camera and attack set. Most of the gap is the
decision threshold, not the ranking: see [EXPERIMENTS.md](EXPERIMENTS.md) run 004. Weights trained on
these datasets are not published.

## Privacy

The service never stores images. The audit log (`logs/audit.jsonl`, one JSON line per request) keeps
the decision, scores, thresholds, model versions and SHA-256 hashes of the two uploads.

## Data and licences

No dataset images are in this repository. Evaluation data stays on the research server; only code and
numbers are published. The InsightFace model pack is downloaded at start-up and is licensed for
non-commercial research only.

## Development

```bash
uv sync                 # installs API, dev and training dependencies
uv run pytest           # tests use a fake matcher: no models or face images needed
uv run ruff check .
```
