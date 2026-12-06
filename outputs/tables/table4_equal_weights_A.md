# Table 4 — Equal weights: VE and VE_std by layer, helix-linear and period 10, template A

VE_std is the same fit with every coordinate counted equally (the pre-registered robustness check of docs/PROTOCOL.md §3.3). Claims about depth use layers 0–11, where the two scores agree; at layer 12 they differ (a few coordinates with a very large variance dominate VE there; Timkey & van Schijndel 2021).

| layer | full: helix-linear VE | full: helix-linear VE_std | full: period 10 VE | full: period 10 VE_std | 10–99: helix-linear VE | 10–99: helix-linear VE_std | 10–99: period 10 VE | 10–99: period 10 VE_std |
|---|---|---|---|---|---|---|---|---|
| 0 | 27.8 | 25.7 | 3.4 | 3.1 | 49.2 | 45.7 | 5.6 | 5.3 |
| 1 | 31.8 | 28.9 | 4.7 | 4.6 | 50.8 | 47.6 | 7.4 | 7.3 |
| 2 | 33.4 | 30.7 | 4.6 | 4.5 | 52.1 | 48.5 | 7.1 | 7.0 |
| 3 | 34.1 | 31.5 | 4.7 | 4.6 | 52.1 | 48.5 | 7.2 | 7.2 |
| 4 | 34.4 | 32.3 | 4.6 | 4.7 | 52.9 | 49.7 | 7.2 | 7.5 |
| 5 | 35.2 | 32.8 | 4.5 | 4.6 | 53.4 | 50.1 | 7.1 | 7.3 |
| 6 | 35.6 | 33.2 | 4.3 | 4.4 | 53.5 | 50.2 | 7.2 | 7.4 |
| 7 | 36.4 | 33.8 | 4.4 | 4.6 | 54.4 | 51.0 | 7.3 | 7.5 |
| 8 | 38.1 | 35.1 | 4.7 | 4.9 | 55.7 | 52.4 | 7.9 | 8.1 |
| 9 | 38.5 | 35.2 | 4.7 | 5.0 | 55.7 | 52.3 | 8.2 | 8.3 |
| 10 | 38.6 | 35.4 | 5.5 | 5.7 | 56.6 | 52.8 | 9.3 | 9.4 |
| 11 | 38.0 | 34.8 | 5.8 | 6.1 | 57.7 | 53.6 | 9.5 | 9.7 |
| 12 | 31.9 | 34.1 | 4.2 | 6.1 | 59.8 | 52.9 | 9.5 | 10.0 |

Sentence "The number n", numbers written with a space in front (full: m = 362, 10–99: m = 90). Cell = VE % or VE_std %, one decimal. No luck bars or stars: VE_std has no shuffle null. Layer 12 has the final LayerNorm applied.
