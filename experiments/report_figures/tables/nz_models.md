**Noise-class models: 33 classes, 4,000 windows per waveform class and 3,996 noise windows**

| name in this packet | used for | run | training channels | training AWGN | best epoch | synthetic val, clean | synthetic val, AWGN | synthetic val, InH channels + AWGN | synthetic val, POWDER 10-09 channels + AWGN | synthetic val, POWDER 10-23 channels + AWGN | synthetic val, POWDER 11-07 channels + AWGN |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | InH; POWDER 10-16, 10-23, 11-07 | nz_inh_noaug | none | none | 59 | 95.3% | 83.3% | 56.3% | 46.8% | 55.2% | 59.4% |
| Baseline + AWGN | InH; POWDER 10-16, 10-23, 11-07 | nz_inh_baseline | none | 0 to 30 dB | 111 | 94.1% | 95.3% | 64.6% | 54.1% | 62.1% | 67.3% |
| CMAT + AWGN | InH | nz_inh_cmat | InH, 3,453 estimates; not applied to noise | 0 to 30 dB | 120 | 94.0% | 93.6% | 94.9% | - | - | - |
| CMAT + AWGN | POWDER 10-16 | nz_ota_cmat | POWDER 10-09, 126 estimates; not applied to noise | 0 to 30 dB | 119 | 83.2% | 82.6% | - | 95.3% | - | - |
| CMAT + AWGN | POWDER 10-23 | nz_p1023_cmat | POWDER 10-23, 135 estimates; not applied to noise | 0 to 30 dB | 113 | 90.8% | 91.1% | - | - | 95.3% | - |
| CMAT + AWGN | POWDER 11-07 | nz_p1107_cmat | POWDER 11-07, 135 estimates; not applied to noise | 0 to 30 dB | 119 | 94.8% | 94.2% | - | - | - | 96.0% |
