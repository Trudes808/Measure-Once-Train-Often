**Noise-class models: 33 classes, 4,000 windows per waveform class and 3,996 noise windows; the 4,944 transmitter-silent observations of the waveform windows are labelled noise**

| name in this packet | used for | run | training channels | training AWGN | best epoch | synthetic val, clean | synthetic val, AWGN | synthetic val, InH channels + AWGN | synthetic val, POWDER 10-09 channels + AWGN | synthetic val, POWDER 10-23 channels + AWGN | synthetic val, POWDER 11-07 channels + AWGN |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | InH; POWDER 10-16, 10-23, 11-07 | nz_inh_noaug | none | none | 47 | 96.3% | 85.5% | 57.7% | 48.9% | 56.1% | 60.3% |
| Baseline + AWGN | InH; POWDER 10-16, 10-23, 11-07 | nz_inh_baseline | none | 0 to 30 dB | 105 | 94.9% | 97.2% | 65.3% | 54.8% | 63.4% | 68.3% |
| CMAT + AWGN | InH | nz_inh_cmat | InH, 3,453 estimates; not applied to noise | 0 to 30 dB | 117 | 93.5% | 95.6% | 96.4% | - | - | - |
| CMAT + AWGN | POWDER 10-16 | nz_ota_cmat | POWDER 10-09, 126 estimates; not applied to noise | 0 to 30 dB | 120 | 81.8% | 83.8% | - | 95.8% | - | - |
| CMAT + AWGN | POWDER 10-23 | nz_p1023_cmat | POWDER 10-23, 135 estimates; not applied to noise | 0 to 30 dB | 115 | 93.6% | 93.7% | - | - | 97.5% | - |
| CMAT + AWGN | POWDER 11-07 | nz_p1107_cmat | POWDER 11-07, 135 estimates; not applied to noise | 0 to 30 dB | 119 | 93.6% | 95.4% | - | - | - | 96.9% |
