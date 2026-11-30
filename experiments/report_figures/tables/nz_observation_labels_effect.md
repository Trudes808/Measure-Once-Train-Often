**Noise-class models before and after labelling per observation: the first runs labelled every observation by its window; accuracy and signal called noise at SINR ≥ 0 dB**

| test sets | model | accuracy: first runs, window labels | accuracy: first runs, observation labels | accuracy: retrained, observation labels | retraining, points | silent called noise: first runs | silent called noise: retrained | noise windows called noise: first runs | noise windows called noise: retrained | signal called noise: first runs | signal called noise: retrained |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| InH, both packages | Baseline | 57.0% | 57.6% | 56.5% | -1.1 | 97.5% | 97.8% | 94.6% | 95.3% | 5.3% | 5.8% |
| InH, both packages | Baseline + AWGN | 62.3% | 63.0% | 62.5% | -0.5 | 93.6% | 95.2% | 89.4% | 91.8% | 0.6% | 0.7% |
| InH, both packages | CMAT + AWGN | 90.6% | 91.5% | 91.8% | 0.3 | 92.2% | 89.2% | 92.0% | 89.0% | 0.2% | 0.2% |
| POWDER, all days | Baseline | 57.4% | 58.1% | 57.4% | -0.7 | 96.3% | 97.1% | 91.3% | 92.4% | 7.7% | 8.3% |
| POWDER, all days | Baseline + AWGN | 66.6% | 67.4% | 67.2% | -0.2 | 94.0% | 94.7% | 90.7% | 91.0% | 0.7% | 0.6% |
| POWDER, all days | CMAT + AWGN | 95.0% | 96.1% | 95.7% | -0.4 | 94.6% | 94.6% | 91.2% | 89.2% | 0.5% | 0.5% |
| all ten test sets | Baseline | 57.2% | 57.8% | 56.9% | -0.9 | 96.6% | 97.2% | 92.4% | 93.4% | 6.5% | 7.0% |
| all ten test sets | Baseline + AWGN | 64.4% | 65.1% | 64.8% | -0.3 | 93.9% | 94.8% | 90.2% | 91.2% | 0.6% | 0.7% |
| all ten test sets | CMAT + AWGN | 92.8% | 93.8% | 93.7% | 0.0 | 94.0% | 93.3% | 91.5% | 89.2% | 0.3% | 0.4% |
| InH · package A | CMAT + AWGN | 94.4% | 95.7% | 95.5% | -0.3 | 92.5% | 89.5% | 90.8% | 88.5% | 0.2% | 0.2% |
| InH · package B | CMAT + AWGN | 83.0% | 83.1% | 84.5% | 1.4 | 83.8% | 79.0% | 94.1% | 90.0% | 0.2% | 0.2% |
| POWDER 10-16 · Moran TX | CMAT + AWGN | 94.0% | 94.0% | 93.6% | -0.5 | 99.0% | 100.0% | 99.3% | 100.0% | 0.1% | 0.2% |
| POWDER 10-16 · USTAR TX | CMAT + AWGN | 89.0% | 89.8% | 92.3% | 2.4 | 98.5% | 99.9% | 99.0% | 99.8% | 0.6% | 1.4% |
| POWDER 10-23 · Moran → USTAR roof | CMAT + AWGN | 94.1% | 95.7% | 96.3% | 0.6 | 92.8% | 90.3% | 86.7% | 85.6% | 0.2% | 0.2% |
| POWDER 10-23 · EBC → Guesthouse | CMAT + AWGN | 93.9% | 96.3% | 96.6% | 0.3 | 96.4% | 99.3% | 96.9% | 99.6% | 0.2% | 0.3% |
| POWDER 10-23 · Guesthouse → EBC | CMAT + AWGN | 93.6% | 95.7% | 95.9% | 0.2 | 93.3% | 97.8% | 94.9% | 97.6% | 0.2% | 0.4% |
| POWDER 11-07 · Moran → USTAR roof | CMAT + AWGN | 95.7% | 96.8% | 96.0% | -0.8 | 88.8% | 84.7% | 79.5% | 71.5% | 0.2% | 0.2% |
| POWDER 11-07 · EBC → Guesthouse | CMAT + AWGN | 94.9% | 95.4% | 94.8% | -0.6 | 97.2% | 98.5% | 97.9% | 98.9% | 1.3% | 1.3% |
| POWDER 11-07 · Guesthouse → EBC | CMAT + AWGN | 96.2% | 96.5% | 95.9% | -0.6 | 95.8% | 97.6% | 94.5% | 95.0% | 0.7% | 0.7% |
