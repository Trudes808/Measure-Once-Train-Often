# CMAT on the POWDER OTA captures: Moran vs USTAR

This applies the InH process (`../inh_cmat`) to the POWDER over-the-air captures of 2026-10-16. T-PRIME models
trained on the synthetic library, with and without measured-channel augmentation (CMAT), are tested on the two
transmitters' captures, the way InH packages A and B were compared.

Results are in [`compare_ota.ipynb`](compare_ota.ipynb), with figures in `results/figures/` and numbers in
`results/results.json`. A summary is at the end of this file.

## Data

| what | where |
|---|---|
| cleaned OTA arrays, per class, native sample rate, one copy each | `/mnt/hdd/waveform_datasets/POWDER_cleaned` (`README.txt`, `metadata.csv`) |
| channel library (measured 2026-10-09 on the same links) | `/mnt/hdd/CMAT_channels/POWDER` (has its own `README.md`) |
| source waveform library | `/mnt/hdd/waveform_datasets/wireless_waveforms` |

* **Campaign:** the lean A packages were sent at 3375 MHz between POWDER rooftop B210s (TX gain 80, RX gain 40,
  30.72 MS/s). The lean packages are the modulation, protocol and radar subsets of InH package A, so they carry the
  same tastes and payloads.
* **Moran** transmitted to guesthouse and ustar: 3,943 arrays.
* **USTAR** transmitted to moran and ebc: 2,290 arrays.
  * 2,164 of these are slots placed by schedule inference, flagged `unverified_schedule_slot`. Their windows read
    about -20 dB SINR, which is noise.
  * The other 126 are `reference_supported`, at a median of -2.8 dB.
* **Low-rate classes:** DSB-AM, SSB-AM and WBFM have 8 arrays each and LoRa 16. The lean packages keep only their
  two shortest tastes.
* **No sounding:** the lean packages have no OFDM header. The channels therefore come from the 2026-10-09
  sounding captures on the same links, a week earlier. They cover moran->ustar, moran->guesthouse, moran->ebc,
  ustar->moran and ustar->ebc: 126 estimates, 108 of them on Moran-transmitted links.

## Pipeline

| step | script | output |
|---|---|---|
| channel library | `build_channel_library.py` | `/mnt/hdd/CMAT_channels/POWDER/{all,moran_tx,ustar_tx}`, `index.csv` |
| real test sets | `make_real_set.py` | `data/OTA_REAL/{moran,ustar}.npz` |
| training | `train.sh` | `checkpoints/<run>/`, `logs/<run>.log` |
| evaluation | `eval_ota.py` | `results/results.json`, `results/preds_*.npz` (argmax and per-observation class probabilities), `results/test_meta.npz` |
| notebook | `build_notebook.py` -> `compare_ota.ipynb` | `results/figures/*.png` |
| all of the above after training | `finish_pipeline.sh` | |

`ota_common.py` imports the class list, source loader and window rule from `../inh_cmat/inh_common.py`. The
synthetic training set is the InH one: `data/OTA_SYNTH` links to `../inh_cmat/data/INH_SYNTH`, the same 4,000
windows per class at native rates. That set is site-independent, so the InH baselines need no retraining.

* **Test windows:** 1024 samples at native rate, up to 8 per array, drawn where the aligned source holds signal.
  * Moran: 31,544 windows.
  * USTAR: 18,320 windows.
* **SINR:** least-squares fit of the aligned source through taps -4..4, against the residual (as for InH).
* **Channel mapping:** `--chan_mapping physical`, which samples the measured channel at each window's own bin
  frequencies.

## Models

| model | channels | training AWGN | trained in |
|---|---|---|---|
| `inh_baseline` | none | 0-30 dB | `../inh_cmat` |
| `inh_noaug` | none | none | `../inh_cmat` |
| `inh_phase` | flat, random phase | 0-30 dB | `../inh_cmat` |
| `inh_cmat` | InH lab channels (another site) | 0-30 dB | `../inh_cmat` |
| `ota_cmat` | all POWDER links | 0-30 dB | here |
| `ota_cmat_moran` | Moran-transmitted links only | 0-30 dB | here |
| `ota_cmat_ustar` | USTAR-transmitted links only | 0-30 dB | here |
| `ota_lowsnr_baseline` | none | -10-30 dB | here |
| `ota_lowsnr_cmat` | all POWDER links | -10-30 dB | here |

Hyperparameters match the InH runs: 6 layers, slice 64, sequence 16, lr 2e-4, batch 122, up to 120 epochs, and
early stopping at patience 15 with 1% min delta. The low-SNR pair is an addition to the InH recipe. Most POWDER
windows are below 0 dB, while the InH recipe trains at 0-30 dB.

## Results (2026-10-21)

Accuracy over all windows and at SINR thresholds, plus USTAR's 126 reference-supported arrays (2,016 observations,
median -2.8 dB):

| model | Moran, all | Moran, >= -5 dB | Moran, >= 0 dB | USTAR, all | USTAR, >= -5 dB | USTAR, >= 0 dB | USTAR, reference-supported |
|---|---|---|---|---|---|---|---|
| Baseline | 16.0% | 44.4% | 57.5% | 7.7% | 49.8% | 56.9% | 33.8% |
| Baseline, no AWGN | 9.6% | 22.7% | 43.1% | 3.2% | 29.0% | 39.9% | 22.0% |
| Random phase only | 23.4% | 68.4% | 91.6% | 9.6% | 69.3% | 74.8% | 50.8% |
| CMAT, InH channels | 25.7% | 67.0% | 89.2% | 10.5% | 74.5% | 79.4% | 55.4% |
| CMAT, POWDER channels | 26.2% | 73.5% | 92.3% | 10.5% | 86.9% | 92.9% | 68.3% |
| CMAT, Moran-link channels | 27.5% | 76.4% | 93.5% | 10.2% | 82.0% | 91.2% | 64.4% |
| CMAT, USTAR-link channels | 23.7% | 64.1% | 80.9% | 9.5% | 70.6% | 79.2% | 53.6% |
| Baseline, AWGN -10-30 | 21.9% | 51.5% | 60.5% | 7.1% | 50.8% | 52.9% | 36.3% |
| CMAT, POWDER channels, AWGN -10-30 | 33.0% | 79.8% | 93.4% | 10.7% | 88.8% | 91.4% | 71.0% |

What the runs show:

* **The data sets the ceiling.** 47% of Moran windows and 90% of USTAR windows are below -10 dB, where every model
  is near chance (2-15%). The all-window accuracies mostly reflect that. USTAR's 2,164 schedule-inferred slots read
  about -20 dB (noise), and every model scores 6-8% on them.
* **The InH pattern holds.** Random phase alone takes the baseline from 57% to 92% on Moran at >= 0 dB. The
  no-AWGN baseline is worst everywhere.
* **Measured POWDER channels add the most on the USTAR links and at the margin.**
  * At >= 0 dB, CMAT with POWDER channels scores 92-93% on both transmitters. Random phase reaches 75% on USTAR
    and CMAT with InH channels 79%.
  * On USTAR's reference-supported arrays, POWDER-channel CMAT scores 68%, against 51% for random phase and 55% for
    InH channels.
  * The clearest single case is USTAR -> ebc, whose measured channel is a comb of deep notches. At >= 0 dB,
    POWDER-channel CMAT scores 96%, random phase 85%, InH-channel CMAT 57% and the baseline 41%.
  * Between -5 and 0 dB on Moran, POWDER-channel CMAT scores 61%, against 53% for random phase and 52% for InH
    channels.
* **Channel library size mattered more than matching the transmitter.** The Moran-link library (108 estimates)
  does well on both sets: 93.5% on Moran and 91.2% on USTAR at >= 0 dB. The USTAR-link library (18 estimates,
  one capture per link) is weaker on both: 80.9% on Moran and 79.2% on USTAR, and only 76% on clean synthetic
  validation. So on USTAR's own data, the other transmitter's larger library beat the matching but tiny one.
* **Training down to -10 dB helps at low SINR without costing the high end.** CMAT trained at -10-30 dB scores
  30% vs 14% on Moran windows at -10 to -5 dB, 71% vs 61% at -5 to 0 dB, and 45% vs 31% on USTAR at -10 to
  -5 dB. Above 0 dB the two are within 2 points, apart from USTAR's small 5-10 dB bin (244 observations).
* **Moran vs USTAR on the same classes.** Above 0 dB, USTAR has only 5 classes with at least 30 observations,
  against Moran's 24. Those 5 are NB-IoT, Zigbee, OFDM-Generic, Phase-Coded-Binary and Polyphase-Coded, the kinds
  of tastes the dataset used as timing references. Balanced over those 5 classes at >= 0 dB:

  | model | Moran | USTAR |
  |---|---|---|
  | Baseline | 53% | 52% |
  | Random phase | 80% | 84% |
  | CMAT, InH channels | 76% | 80% |
  | CMAT, POWDER channels | 82% | 92% |
  | CMAT, POWDER channels, -10-30 dB | 87% | 89% |

Caveats:

* All runs are single seeds, and all five new runs reached the 120-epoch cap.
* The channels were measured a week before the test captures. The USTAR library rests on one capture per link.
* USTAR's above-threshold windows cover a handful of classes, and many Moran classes never reach 0 dB. WiFi,
  5G NR and ATSC have no Moran windows above 0 dB.
* The test packages carry the training payloads (package A), so they test the channel and hardware gap, not
  unseen payloads (see the InH A/B analysis).
