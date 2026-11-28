**POWDER 2026-10-23: accuracy per link**

| model | Moran → USTAR roof, all | Moran → USTAR roof, SINR ≥ 10 dB | EBC → Guesthouse, all | EBC → Guesthouse, SINR ≥ 10 dB | Guesthouse → EBC, all | Guesthouse → EBC, SINR ≥ 10 dB | synthetic val, clean | synthetic val, 10-23 channels + AWGN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 61.2% | 65.9% | 58.4% | 63.5% | 57.4% | 63.6% | 95.4% | 53.9% |
| Baseline + AWGN | 66.6% | 69.1% | 66.2% | 68.7% | 66.4% | 67.6% | 92.6% | 60.0% |
| Random phase + AWGN | 95.3% | 97.3% | 94.3% | 97.0% | 93.7% | 98.4% | 94.2% | 94.1% |
| CMAT + AWGN, InH channels | 94.0% | 97.0% | 92.1% | 96.6% | 92.0% | 98.2% | 93.4% | 94.7% |
| CMAT + AWGN, 10-09 channels | 83.4% | 86.7% | 80.1% | 93.1% | 83.5% | 95.5% | 84.0% | 84.2% |
| CMAT + AWGN | 94.6% | 96.8% | 94.5% | 97.1% | 93.5% | 98.2% | 92.0% | 95.8% |
| CMAT + AWGN, X310-link channels | 75.9% | 78.0% | 70.0% | 75.2% | 70.2% | 76.1% | 61.7% | 80.4% |
| CMAT + AWGN, B210-link channels | 91.5% | 94.5% | 94.0% | 97.1% | 94.1% | 98.4% | 90.8% | 94.9% |
| CMAT + AWGN, 10-09 + 10-23 channels | 94.9% | 97.4% | 94.4% | 97.4% | 93.3% | 98.7% | 94.1% | 96.2% |
| CMAT + AWGN, 10-23 channels with random phase | 94.8% | 97.1% | 94.3% | 97.2% | 94.0% | 98.5% | 94.0% | 95.9% |
