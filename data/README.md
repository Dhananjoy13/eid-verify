# Data

No dataset images are stored in this repository. Each dataset must be obtained from its owner under
its own licence. Scripts take dataset locations as arguments; nothing here depends on a particular
server.

## Face match (evaluation only)

| Dataset | Used for | Source |
|---|---|---|
| LFW (112×112 aligned, 6,000 pairs) | FMR / FNMR | [vis-www.cs.umass.edu/lfw](http://vis-www.cs.umass.edu/lfw/) |
| DigiFace-1M (synthetic) | 2×10⁸ impostor pairs for low-FMR thresholds | [microsoft/DigiFace1M](https://github.com/microsoft/DigiFace1M) (non-commercial research) |

## Liveness / PAD: OCIM benchmark (training and evaluation, weights not published)

The standard cross-dataset protocol: train on three datasets, test on the fourth.

| Dataset | Videos (bona fide / attack) | Subjects | Attacks | Source |
|---|---|---|---|---|
| **O**ULU-NPU | 990 / 3,960 | 55 | print ×2 printers, replay ×2 displays; 6 phones | [OULU-NPU](https://sites.google.com/site/oulunpudatabase) |
| **C**ASIA-FASD | 150 / 450 | 50 | warped print, cut print, replay | CBSR, CASIA |
| Replay-Attack (**I**diap) | 200 / 1,000 | 50 | print, phone and tablet replay | [Idiap](https://www.idiap.ch/en/dataset/replayattack) |
| **M**SU-MFSD (public part) | 70 / 210 | 35 | print, phone and tablet replay | MSU |

Prepared with `scripts/extract_pad_frames.py`: 10 evenly spaced frames per video, SCRFD face
detection (same detector as the API), largest face, square crop at 2× the face box, 320×320 JPEG.
Splits follow each dataset's official protocol (subject-disjoint train / dev / test; CASIA and MSU
have no dev split).
