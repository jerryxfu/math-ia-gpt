# Table 3 — Validation on wpe, the known helix (docs/PROTOCOL.md §4)

| quantity | value |
|---|---|
| positions used | 1–1022 (m = 1022) |
| VE_PCA3 (ceiling) | 91.1 |
| T* (best period) | 575.8 |
| VE(T*) | 83.9 |
| null p99 at T* (k = 3) | 0.6 |
| null mean at T* | 0.29 |
| analytic null k/(m−1) | 0.29 |
| VE(T*) / VE_PCA3 | 0.92 (needs ≥ 0.6) |
| **verdict** | **PASS** |

Control: the number rules fitted on the position vectors (docs/PROTOCOL.md §4.4):

| model | VE % (p99 %) | k/(m−1) % |
|---|---|---|
| linear (n) | 25.1 (0.3)★ | 0.10 |
| log (ln(n+1)) | 18.8 (0.3)★ | 0.10 |
| digits (control) | 11.7 (0.6)★ | 0.29 |
| period 2 | 0.0 (0.3) | 0.10 |
| period 5 | 0.0 (0.5) | 0.20 |
| period 10 | 0.0 (0.4) | 0.20 |
| period 100 | 0.3 (0.5) | 0.20 |
| helix-linear | 25.3 (1.3)★ | 0.78 |
| helix-log | 19.0 (1.3)★ | 0.78 |
