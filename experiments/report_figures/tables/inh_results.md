**InH: synthetic validation and real accuracy on packages A and B**

| model | synthetic val, clean | synthetic val, AWGN | synthetic val, channels + AWGN | package A, all | package A, SINR ≥ 0 dB | package A, SINR ≥ 10 dB | package B, all | package B, SINR ≥ 0 dB | package B, SINR ≥ 10 dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 95.4% | 83.5% | 55.3% | 53.4% | 57.0% | 61.1% | 55.2% | 56.4% | 59.1% |
| Baseline + AWGN | 92.6% | 94.8% | 62.3% | 60.5% | 62.8% | 65.3% | 56.8% | 57.7% | 59.6% |
| Random phase + AWGN | 94.2% | 96.1% | 90.7% | 88.2% | 91.5% | 94.5% | 79.5% | 80.7% | 83.2% |
| CMAT + AWGN | 93.4% | 94.3% | 95.3% | 91.0% | 94.5% | 96.1% | 83.3% | 84.6% | 86.2% |
| CMAT + AWGN, held-out runs | - | - | - | 88.7% | 92.2% | 94.8% | 82.0% | 83.4% | 85.5% |
| CMAT + AWGN, original FFT mapping | 93.4% | 95.2% | 93.9% | 90.9% | 94.4% | 96.2% | 81.8% | 83.2% | 85.3% |
