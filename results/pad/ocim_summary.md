| Protocol | HTER % | APCER % | BPCER % | worst attack APCER % | AUC % | BPCER@APCER10 % | oracle EER % | source-val HTER % |
|---|---|---|---|---|---|---|---|---|
| OCI->M | 15.1 ± 1.3 | 4.4 ± 2.0 | 25.7 ± 4.2 | 10.0 ± 3.1 | 95.9 ± 1.1 | 11.9 ± 3.7 | 10.9 ± 1.4 | 0.4 |
| OMI->C | 25.1 ± 2.2 | 26.7 ± 11.2 | 23.5 ± 8.7 | 39.3 ± 16.4 | 83.9 ± 2.0 | 40.7 ± 4.5 | 23.1 ± 2.7 | 0.6 |
| OCM->I | 29.8 ± 5.3 | 1.5 ± 0.6 | 58.2 ± 11.2 | 2.5 ± 1.0 | 88.4 ± 1.9 | 31.5 ± 2.5 | 20.7 ± 1.6 | 0.9 |
| ICM->O | 28.1 ± 0.8 | 47.7 ± 1.9 | 8.6 ± 3.4 | 65.8 ± 1.2 | 83.3 ± 2.2 | 48.6 ± 5.4 | 24.8 ± 2.1 | 0.4 |

APCER by attack type (mean over seeds, %):

- OCI->M: print 10.0, replay 1.7
- OMI->C: cut_photo 38.0, print 33.1, replay 8.9
- OCM->I: print 2.5, replay 0.0
- ICM->O: print_1 52.2, print_2 65.8, replay_1 43.6, replay_2 29.3
