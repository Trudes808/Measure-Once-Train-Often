**Accuracy by SNR bin; bins with fewer than 200 observations are left out**

| test set | model | -10 to -5 dB | -5 to 0 dB | 0 to 5 dB | 5 to 10 dB | 10 to 15 dB | 15 to 20 dB | 20 to 25 dB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HCRO · X410 captures | Baseline | 23.3% | 13.4% | 23.2% | 65.0% | 63.8% | 64.7% | 63.3% |
| HCRO · X410 captures | Baseline + AWGN | 11.8% | 49.8% | 50.8% | 72.3% | 65.9% | 69.8% | 69.2% |
| HCRO · X410 captures | CMAT + AWGN | 20.5% | 52.1% | 85.5% | 94.9% | 95.5% | 91.3% | 93.5% |
| HCRO · noise-class variant | Baseline | 0.0% | 0.3% | 13.4% | 54.9% | 61.6% | 78.3% | 74.1% |
| HCRO · noise-class variant | Baseline + AWGN | 2.6% | 21.7% | 60.0% | 65.6% | 76.6% | 79.9% | 77.6% |
| HCRO · noise-class variant | CMAT + AWGN | 17.4% | 48.9% | 88.7% | 97.6% | 94.1% | 94.4% | 95.4% |
| InH · package A | Baseline | 4.6% | 17.9% | 44.3% | 46.7% | 58.6% | 59.4% | 63.6% |
| InH · package A | Baseline + AWGN | 22.8% | 40.1% | 57.3% | 54.5% | 64.5% | 64.2% | 67.4% |
| InH · package A | CMAT + AWGN | 38.9% | 58.1% | 87.3% | 91.9% | 93.9% | 96.1% | 97.0% |
| InH · package B | Baseline | - | 20.9% | 44.8% | 47.6% | 55.1% | 63.1% | 60.1% |
| InH · package B | Baseline + AWGN | - | 32.3% | 52.2% | 49.9% | 55.2% | 64.8% | 60.3% |
| InH · package B | CMAT + AWGN | - | 46.5% | 74.6% | 81.2% | 83.5% | 89.2% | 85.6% |
| POWDER 10-09 · emulated, six classes | Baseline | 16.8% | 17.8% | 30.6% | 50.7% | 57.1% | 60.4% | 60.9% |
| POWDER 10-09 · emulated, six classes | Baseline + AWGN | 19.6% | 32.2% | 56.6% | 62.2% | 62.0% | 62.6% | 62.1% |
| POWDER 10-09 · emulated, six classes | CMAT + AWGN | 18.9% | 34.6% | 64.7% | 75.3% | 77.8% | 79.4% | 79.3% |
| POWDER 10-09 · real OFDM sounding | Baseline | 5.7% | 7.0% | 34.7% | 85.6% | - | - | - |
| POWDER 10-09 · real OFDM sounding | Baseline + AWGN | 23.0% | 15.2% | 52.9% | 97.5% | - | - | - |
| POWDER 10-09 · real OFDM sounding | CMAT + AWGN | 26.6% | 22.2% | 51.8% | 74.8% | - | - | - |
| POWDER 10-16 · Moran TX | Baseline | 6.0% | 9.0% | 38.6% | 54.2% | - | - | - |
| POWDER 10-16 · Moran TX | Baseline + AWGN | 6.2% | 35.6% | 58.1% | 55.4% | - | - | - |
| POWDER 10-16 · Moran TX | CMAT + AWGN | 13.5% | 60.9% | 90.2% | 98.0% | - | - | - |
| POWDER 10-16 · USTAR TX | Baseline | 0.0% | 16.0% | 33.5% | 68.9% | - | - | - |
| POWDER 10-16 · USTAR TX | Baseline + AWGN | 10.0% | 41.3% | 56.5% | 59.0% | - | - | - |
| POWDER 10-16 · USTAR TX | CMAT + AWGN | 30.6% | 79.7% | 93.6% | 89.8% | - | - | - |
| POWDER 10-23 · Moran → USTAR roof | Baseline | - | - | 1.9% | 45.3% | 65.1% | 60.2% | 75.1% |
| POWDER 10-23 · Moran → USTAR roof | Baseline + AWGN | - | - | 35.6% | 57.6% | 69.3% | 64.8% | 73.6% |
| POWDER 10-23 · Moran → USTAR roof | CMAT + AWGN | - | - | 82.3% | 84.9% | 95.6% | 98.8% | 98.8% |
| POWDER 10-23 · EBC → Guesthouse | Baseline | - | - | 8.7% | 56.1% | 61.8% | 66.6% | 60.8% |
| POWDER 10-23 · EBC → Guesthouse | Baseline + AWGN | - | - | 40.7% | 65.3% | 68.2% | 72.0% | 59.3% |
| POWDER 10-23 · EBC → Guesthouse | CMAT + AWGN | - | - | 81.2% | 92.2% | 95.4% | 98.9% | 99.3% |
| POWDER 10-23 · Guesthouse → EBC | Baseline | - | 3.4% | 38.5% | 62.8% | 64.4% | 59.8% | - |
| POWDER 10-23 · Guesthouse → EBC | Baseline + AWGN | - | 51.7% | 56.8% | 71.0% | 69.3% | 60.2% | - |
| POWDER 10-23 · Guesthouse → EBC | CMAT + AWGN | - | 78.3% | 83.5% | 93.9% | 97.9% | 99.5% | - |
| POWDER 11-07 · Moran → USTAR roof | Baseline | 4.2% | 15.5% | 47.3% | 58.4% | 63.3% | 64.4% | 66.8% |
| POWDER 11-07 · Moran → USTAR roof | Baseline + AWGN | 12.7% | 47.2% | 61.7% | 65.8% | 67.3% | 68.0% | 66.9% |
| POWDER 11-07 · Moran → USTAR roof | CMAT + AWGN | 17.1% | 68.4% | 90.6% | 95.1% | 96.2% | 98.5% | 99.2% |
| POWDER 11-07 · EBC → Guesthouse | Baseline | 3.4% | 14.1% | 44.8% | 60.4% | 65.8% | 77.4% | 65.5% |
| POWDER 11-07 · EBC → Guesthouse | Baseline + AWGN | 10.4% | 44.6% | 59.7% | 65.4% | 68.0% | 76.7% | 65.6% |
| POWDER 11-07 · EBC → Guesthouse | CMAT + AWGN | 17.2% | 65.3% | 89.6% | 97.9% | 99.3% | 98.9% | 99.2% |
| POWDER 11-07 · Guesthouse → EBC | Baseline | 3.9% | 13.9% | 49.2% | 59.7% | 72.6% | 73.3% | 61.6% |
| POWDER 11-07 · Guesthouse → EBC | Baseline + AWGN | 13.2% | 45.4% | 62.0% | 63.3% | 72.6% | 73.4% | 61.2% |
| POWDER 11-07 · Guesthouse → EBC | CMAT + AWGN | 19.5% | 65.9% | 92.1% | 98.9% | 99.0% | 99.6% | 100.0% |
