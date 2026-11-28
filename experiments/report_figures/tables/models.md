**Every model in the packet: training data and the run it comes from**

| name in this packet | used for | run | synthetic training set | training channels | channel mapping | training AWGN | best epoch |
|---|---|---|---|---|---|---|---:|
| Baseline | HCRO; POWDER 10-09 | noaug | six-class, 10,000 windows per class at 30.72 MS/s | none | - | none | 73 |
| Baseline + AWGN | HCRO | ssmfix_baseline | six-class, 10,000 windows per class at 30.72 MS/s | none | - | 5 to 30 dB | 88 |
| CMAT + AWGN | HCRO | ssmfix_shiftfix_cmat | six-class, 10,000 windows per class at 30.72 MS/s | HCRO, 308 estimates | original FFT mapping, shift fixed | 5 to 30 dB | 115 |
| Baseline | HCRO noise-class variant | nz_noaug | six-class, 10,000 windows per class at 30.72 MS/s, OFDM replaced by noise | none | - | none | 63 |
| Baseline + AWGN | HCRO noise-class variant | nz_baseline | six-class, 10,000 windows per class at 30.72 MS/s, OFDM replaced by noise | none | - | 5 to 30 dB | 71 |
| CMAT + AWGN | HCRO noise-class variant | nz_cmat_long | six-class, 10,000 windows per class at 30.72 MS/s, OFDM replaced by noise | HCRO, 308 estimates; not applied to noise | original FFT mapping, shift fixed | 5 to 30 dB | 174 |
| Baseline + AWGN | POWDER 10-09 | powder_baseline | six-class, 10,000 windows per class at 30.72 MS/s | none | - | 5 to 30 dB | 62 |
| CMAT + AWGN | POWDER 10-09 | powder_cmatphys | six-class, 10,000 windows per class at 30.72 MS/s | POWDER 10-09 training split, 36 estimates | physical | 5 to 30 dB | 119 |
| CMAT + AWGN, original FFT mapping | POWDER 10-09 | powder_cmat | six-class, 10,000 windows per class at 30.72 MS/s | POWDER 10-09 training split, 36 estimates | original FFT mapping, shift fixed | 5 to 30 dB | 97 |
| Baseline | InH; POWDER 10-16, 10-23, 11-07 | inh_noaug | 32-class, 4,000 windows per class at native rates | none | - | none | 49 |
| Baseline + AWGN | InH; POWDER 10-16, 10-23, 11-07 | inh_baseline | 32-class, 4,000 windows per class at native rates | none | - | 0 to 30 dB | 70 |
| Random phase + AWGN | InH; POWDER 10-16, 10-23, 11-07 | inh_phase | 32-class, 4,000 windows per class at native rates | 360 flat channels with a random phase | physical | 0 to 30 dB | 119 |
| CMAT + AWGN | InH | inh_cmat | 32-class, 4,000 windows per class at native rates | InH, 3,453 estimates, all 13 runs | physical | 0 to 30 dB | 120 |
| CMAT + AWGN, held-out runs | InH | inh_cmat_foldX | 32-class, 4,000 windows per class at native rates | InH fold X, 1,868 estimates, 7 runs | physical | 0 to 30 dB | 116 |
| CMAT + AWGN, held-out runs | InH | inh_cmat_foldY | 32-class, 4,000 windows per class at native rates | InH fold Y, 1,585 estimates, 6 runs | physical | 0 to 30 dB | 120 |
| CMAT + AWGN, original FFT mapping | InH | inh_cmat_fft | 32-class, 4,000 windows per class at native rates | InH, 3,453 estimates | original FFT mapping, shift fixed | 0 to 30 dB | 113 |
| CMAT + AWGN | POWDER 10-16 | ota_cmat | 32-class, 4,000 windows per class at native rates | POWDER 10-09, 126 estimates, five links | physical | 0 to 30 dB | 118 |
| CMAT + AWGN, Moran-link channels | POWDER 10-16 | ota_cmat_moran | 32-class, 4,000 windows per class at native rates | POWDER 10-09, 108 estimates, Moran-transmitted links | physical | 0 to 30 dB | 115 |
| CMAT + AWGN, USTAR-link channels | POWDER 10-16 | ota_cmat_ustar | 32-class, 4,000 windows per class at native rates | POWDER 10-09, 18 estimates, USTAR-transmitted links | physical | 0 to 30 dB | 119 |
| Baseline + AWGN, AWGN −10 to 30 dB | POWDER 10-16 | ota_lowsnr_baseline | 32-class, 4,000 windows per class at native rates | none | - | −10 to 30 dB | 117 |
| CMAT + AWGN, AWGN −10 to 30 dB | POWDER 10-16 | ota_lowsnr_cmat | 32-class, 4,000 windows per class at native rates | POWDER 10-09, 126 estimates | physical | −10 to 30 dB | 109 |
| CMAT + AWGN | POWDER 10-23 | p1023_cmat | 32-class, 4,000 windows per class at native rates | POWDER 10-23, 135 estimates, three links | physical | 0 to 30 dB | 113 |
| CMAT + AWGN, X310-link channels | POWDER 10-23 | p1023_cmat_x310 | 32-class, 4,000 windows per class at native rates | POWDER 10-23, 45 estimates, Moran → USTAR roof | physical | 0 to 30 dB | 116 |
| CMAT + AWGN, B210-link channels | POWDER 10-23 | p1023_cmat_b210 | 32-class, 4,000 windows per class at native rates | POWDER 10-23, 90 estimates, EBC ↔ Guesthouse | physical | 0 to 30 dB | 116 |
| CMAT + AWGN, 10-09 + 10-23 channels | POWDER 10-23 | p1023_cmat_both | 32-class, 4,000 windows per class at native rates | POWDER 10-09 and 10-23, 261 estimates | physical | 0 to 30 dB | 116 |
| CMAT + AWGN, 10-23 channels with random phase | POWDER 10-23 | p1023_cmat_rphase | 32-class, 4,000 windows per class at native rates | POWDER 10-23, each estimate with 8 random phases, 1,080 | physical | 0 to 30 dB | 118 |
| CMAT + AWGN | POWDER 11-07 | p1107_cmat | 32-class, 4,000 windows per class at native rates | POWDER 11-07, 135 estimates, three links | physical | 0 to 30 dB | 119 |
| CMAT + AWGN, AWGN 5 to 30 dB | POWDER 11-07 | p1107_cmat_snr5 | 32-class, 4,000 windows per class at native rates | POWDER 11-07, 135 estimates | physical | 5 to 30 dB | 120 |
