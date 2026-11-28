**HCRO: synthetic validation and real-capture accuracy**

| test set | model | synthetic val, clean | synthetic val, AWGN | synthetic val, channels + AWGN | real, SNR ≥ 0 dB | real, SNR ≥ 5 dB | real, all windows | real, noise windows |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| six classes | Baseline | 99.5% | 96.0% | 65.4% | 59.0% | 63.2% | 51.2% | - |
| six classes | Baseline + AWGN | 99.6% | 99.3% | 69.7% | 68.4% | 70.4% | 59.1% | - |
| six classes | CMAT + AWGN | 98.1% | 98.3% | 98.2% | 92.4% | 93.3% | 83.0% | - |
| noise class in place of OFDM | Baseline | 99.4% | 95.3% | 72.3% | 63.4% | 66.4% | 59.9% | 100.0% |
| noise class in place of OFDM | Baseline + AWGN | 99.6% | 99.3% | 77.2% | 74.7% | 75.5% | 68.3% | 100.0% |
| noise class in place of OFDM | CMAT + AWGN | 98.0% | 98.4% | 98.0% | 94.5% | 94.8% | 84.1% | 99.6% |
