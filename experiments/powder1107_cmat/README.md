# CMAT on the POWDER 2026-11-07 TX-gain sweep

The full package A was sent over the 2026-10-23 links (`../powder1023_cmat`) at a sweep of TX gain settings. This
experiment does three things:

* measures this campaign's channels from its sounding captures;
* trains two CMAT models with them, with training AWGN of 0-30 dB and 5-30 dB;
* tests it, together with the earlier models, at every gain.

The 0-30 dB model is the CMAT model used from here on. The 5-30 dB one is compared below only. The results are in
section 4 of the cross-environment notebook, [`../cross_env/compare_all.ipynb`](../cross_env/compare_all.ipynb), and
the numbers in `results/results.json` and `../cross_env/results/power_sweep_by_gain.csv`.

## Data

| what | where |
|---|---|
| cleaned OTA arrays, `<class>/tx_gain_<g>dB/`, native sample rate, plus sounding | `/mnt/hdd/wireless_waveforms/powder_1107_cleaned` (`README.txt`, `metadata/samples.csv`) |
| raw captures (not used) | `/mnt/hdd/wireless_waveforms/powder_1107_raw` |
| channel library (this campaign's sounding) | `/mnt/hdd/CMAT_channels/POWDER_1107` (has its own `README.md`) |
| source waveform library | `/mnt/hdd/waveform_datasets/wireless_waveforms` (taste -> file from `metadata/tx_package/schedule.csv`) |

| link | receiver | TX gains, dB | arrays |
|---|---|---|---|
| Moran -> USTAR roof | X310, RX gain 25 dB | 40, 45, ..., 75 | 9,462 |
| EBC -> Guesthouse | B210, RX gain 40 dB | 55 (7 of 11 chunks), 60, ..., 75 | 5,494 |
| Guesthouse -> EBC | B210, RX gain 40 dB | 60, ..., 75 | 4,732 |

* **Package:** every gain carries the full package A, 1,056 tastes over 32 classes, with the training payloads.
  Tastes longer than 100 ms were dropped when the package was built.
* **TX gain is a device setting, not calibrated radiated power.** Recordings whose timing could not be recovered
  (mostly the lowest gains) were not exported.
* **Sounding:** 3 captures per link of 15 frames at TX gain 80 dB, giving 135 estimates at 21-34 dB estimate SNR.
  The links are nearly flat (50-75 ns, 1-1.4 dB ripple), as on 10-23.

## Pipeline

| step | script | output |
|---|---|---|
| channel library | `extract_channels.py` | `/mnt/hdd/CMAT_channels/POWDER_1107/{all,x310_link,b210_links}`, `index.csv` |
| real test sets | `make_real_set.py` | `data/REAL/{x310,ebc_gh,gh_ebc}.npz` (windows from every gain, with `tx_gain`) |
| training | `train.sh` | `checkpoints/p1107_cmat{,_snr5}/`, `logs/p1107_cmat{,_snr5}.log` |
| evaluation | `eval_1107.py` | `results/results.json` (by link, gain and SINR), `results/preds_*.npz`, `results/test_meta.npz` |
| notebook section 4 | `../cross_env/build_notebook.py` -> `../cross_env/compare_all.ipynb` | `../cross_env/results/figures/4*.png` |
| evaluation and notebook after training | `finish_pipeline.sh` | |

`p1107_common.py` imports the class list, source loader and window rule from `../inh_cmat/inh_common.py`. The
synthetic training set is the InH one: `data/P1107_SYNTH` holds per-class links to `../inh_cmat/data/INH_SYNTH`.

* **Test windows:** 1024 samples at native rate, up to 8 per array, where the aligned source holds signal.
  * Moran -> USTAR roof: 75,696 windows. Median SINR runs from -15.9 dB at gain 40 to 16.0 dB at gain 75.
  * EBC -> Guesthouse: 43,952 windows, from -13.2 dB at gain 55 to 6.2 dB at gain 75.
  * Guesthouse -> EBC: 37,856 windows, from -10.9 dB at gain 60 to 3.3 dB at gain 75.
* **SINR:** least-squares fit of the aligned source through taps -4..4, against the residual. The dataset's
  `fit_snr_fir9_db` is the same measure over a whole array.

## Models

| model | role in the notebook | channels | training AWGN | trained in |
|---|---|---|---|---|
| `inh_noaug` | Baseline | none | none | `../inh_cmat` |
| `inh_baseline` | Baseline + AWGN | none | 0-30 dB | `../inh_cmat` |
| `p1107_cmat` | CMAT + AWGN | 2026-11-07 channels, all three links (135) | 0-30 dB | here |
| `p1107_cmat_snr5` | not shown (comparison in this README only) | the same channels | 5-30 dB (the HCRO range) | here |
| `inh_phase` | reference | flat, random phase | 0-30 dB | `../inh_cmat` |
| `p1023_cmat` | reference | 2026-10-23 channels, same links | 0-30 dB | `../powder1023_cmat` |
| `ota_lowsnr_cmat` | reference | 2026-10-09 channels | -10-30 dB | `../powder_ota_cmat` |

The hyperparameters match the earlier runs: 6 layers, slice 64, sequence 16, lr 2e-4, batch 122, up to 120 epochs,
and early stopping at patience 15 with 1% min delta.

## Results

Both new models ran the full 120 epochs, with the best validation loss at epoch 119 (`p1107_cmat`) and 120
(`p1107_cmat_snr5`). On the synthetic validation split through the 11-07 channels they score 96.0% and 96.1%.

Accuracy over every transformer observation (2 per window), by link and TX gain. Median SINR is the median window
SINR at that gain.

| link | TX gain, dB | median SINR, dB | Baseline | Baseline + AWGN | CMAT + AWGN | CMAT + AWGN 5-30 dB | random phase | AWGN -10-30 (10-09 channels) |
|---|---|---|---|---|---|---|---|---|
| Moran -> USTAR roof | 40 | -15.9 | 4.4% | 9.0% | 10.0% | 8.6% | 10.4% | 14.8% |
| Moran -> USTAR roof | 45 | -12.2 | 8.0% | 13.2% | 16.0% | 12.4% | 16.0% | 28.5% |
| Moran -> USTAR roof | 50 | -7.6 | 12.9% | 24.9% | 35.7% | 26.2% | 35.7% | 48.4% |
| Moran -> USTAR roof | 55 | -2.8 | 24.9% | 45.0% | 65.3% | 53.9% | 66.9% | 64.4% |
| Moran -> USTAR roof | 60 | 2.7 | 45.8% | 58.4% | 85.0% | 82.6% | 86.2% | 75.4% |
| Moran -> USTAR roof | 65 | 6.8 | 56.7% | 64.6% | 92.6% | 92.9% | 93.5% | 78.7% |
| Moran -> USTAR roof | 70 | 12.5 | 59.9% | 65.9% | 95.3% | 95.5% | 95.7% | 80.7% |
| Moran -> USTAR roof | 75 | 16.0 | 60.6% | 66.3% | 95.3% | 95.7% | 95.8% | 80.6% |
| EBC -> Guesthouse | 55 | -13.2 | 7.1% | 10.8% | 13.8% | 10.6% | 13.4% | 25.7% |
| EBC -> Guesthouse | 60 | -7.4 | 13.8% | 24.9% | 36.6% | 28.1% | 35.7% | 51.9% |
| EBC -> Guesthouse | 65 | -3.6 | 21.8% | 36.8% | 56.1% | 46.1% | 56.0% | 65.7% |
| EBC -> Guesthouse | 70 | 2.0 | 39.8% | 53.5% | 79.0% | 73.7% | 79.4% | 76.1% |
| EBC -> Guesthouse | 75 | 6.2 | 50.4% | 61.0% | 89.3% | 86.2% | 90.2% | 78.6% |
| Guesthouse -> EBC | 60 | -10.9 | 9.0% | 15.8% | 20.3% | 13.7% | 20.2% | 34.8% |
| Guesthouse -> EBC | 65 | -6.1 | 15.1% | 30.4% | 43.8% | 33.4% | 43.8% | 54.5% |
| Guesthouse -> EBC | 70 | -0.9 | 32.0% | 48.7% | 72.2% | 63.9% | 72.5% | 70.9% |
| Guesthouse -> EBC | 75 | 3.3 | 46.6% | 58.4% | 86.9% | 84.0% | 88.1% | 77.4% |

* **CMAT + AWGN beats Baseline + AWGN at every gain on every link.** From 0 dB window SINR up it is at 90-100% on all
  three links. Baseline + AWGN stays at 60-77% there. At SINR >= 0 dB the totals are 95.2 / 94.2 / 95.4%, against
  65.8 / 63.6 / 64.3% (Moran -> USTAR roof / EBC -> Guesthouse / Guesthouse -> EBC).
* **Training AWGN of 5-30 dB matches 0-30 dB from 5 dB SINR up, and loses below it.** In the -5 to 0 dB SINR bin it
  scores 44-48%, against 65-68% for the 0-30 dB model. Most windows of this sweep are below 5 dB: 61% on the X310 link
  and 77-83% on the B210 links. So over all windows the 5-30 dB model is 3-7 points lower (58.3 / 52.1 / 48.7%, against
  61.7 / 58.4 / 55.8%).
* **The 11-07 channels add nothing over random phase.** Random phase only (`inh_phase`) and the 10-23 CMAT model
  (`p1023_cmat`) are within 2 points of `p1107_cmat` at every gain. The links are nearly flat, as on 10-23.
* **The model trained with AWGN down to -10 dB (`ota_lowsnr_cmat`) leads at the lowest gains.** It scores 39-44% in
  the -10 to -5 dB bin, against 17-19% for CMAT + AWGN, but reaches only 81% at the top X310 gain, against 95%.
* **Fallback labels at low gain.** At the lowest gains the AWGN-trained models put 49-72% of all windows on
  Pulsed-CW, and Baseline puts 72-84% on WiFi-11ax, as in the other test sets. The per-waveform heatmap
  (notebook figure 4d) therefore shows high Pulsed-CW accuracy at gain 40 that is not recognition. DSB-AM under CMAT +
  AWGN (93-100% at every gain) is mostly real: its windows sit about 15 dB above the gain's median SINR.
