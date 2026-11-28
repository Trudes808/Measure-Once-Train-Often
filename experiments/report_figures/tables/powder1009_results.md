**POWDER 2026-10-09: emulated six-class set, real OFDM and the cross-site check on HCRO**

| model | run | synthetic val, clean | emulated, AWGN only, 0 to 25 dB | emulated, held-out channels, 0 to 25 dB | real OFDM recall, SNR ≥ 0 dB | real OFDM recall, SNR ≥ 5 dB | real HCRO, SNR ≥ 5 dB |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | hcro:noaug | - | 86.9% | 53.6% | 63.8% | 85.6% | - |
| Baseline + AWGN | powder_baseline | 99.6% | 97.8% | 61.4% | 78.4% | 97.5% | 69.7% |
| CMAT + AWGN | powder_cmatphys | 75.3% | 71.9% | 75.8% | 65.0% | 74.8% | 72.0% |
| CMAT + AWGN, original FFT mapping | powder_cmat | 87.1% | 80.6% | 75.0% | 84.0% | 98.9% | 79.8% |
| Baseline + AWGN, AWGN −10 to 30 dB | powder_lowsnr_baseline | 99.3% | 98.9% | 62.7% | 83.1% | 98.1% | 70.1% |
| CMAT + AWGN, AWGN −10 to 30 dB | powder_lowsnr_cmatphys | 77.2% | 76.6% | 76.5% | 61.0% | 69.8% | 75.1% |
| CMAT + AWGN, original FFT mapping, AWGN −10 to 30 dB | powder_lowsnr_cmat | 82.0% | 80.6% | 74.3% | 81.3% | 97.6% | 78.8% |
| Baseline + AWGN, HCRO run | hcro:ssmfix_baseline | 99.6% | 97.6% | 61.2% | 81.5% | 98.2% | 70.4% |
| CMAT + AWGN, HCRO channels | hcro:ssmfix_shiftfix_cmat | 98.1% | 95.7% | 85.2% | 72.9% | 92.2% | 93.3% |
