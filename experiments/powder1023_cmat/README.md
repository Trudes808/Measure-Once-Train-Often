# CMAT on the POWDER 2026-10-23 captures: X310 link vs B210 links

This applies the InH and 2026-10-16 POWDER process (`../inh_cmat`, `../powder_ota_cmat`) to the POWDER captures of
2026-10-23. T-PRIME models trained on the synthetic library, with and without measured-channel augmentation (CMAT),
are tested on each of the three links. This campaign recorded OFDM sounding on every link, so the new CMAT models use
channels measured on the same day and links as the test data.

Results are in [`compare_1023.ipynb`](compare_1023.ipynb), with figures in `results/figures/` and numbers in
`results/results.json`. A summary is at the end of this file.

## Data

| what | where |
|---|---|
| cleaned OTA arrays, per class, native sample rate, plus sounding | `/mnt/hdd/wireless_waveforms/POWDER_cleaned_1023` (`README.txt`, `metadata.csv`) |
| raw SNR reference intervals (not used here) | `/mnt/hdd/wireless_waveforms/POWDER_SNR_subset_1023` |
| channel library (this campaign's sounding) | `/mnt/hdd/CMAT_channels/POWDER_1023` (has its own `README.md`) |
| source waveform library | `/mnt/hdd/waveform_datasets/wireless_waveforms` |

* **Campaign:** 3383 MHz, TX gain 80 dB on B210s.
* **Moran B210 -> USTAR rooftop X310** (RX gain 25 dB): the full package A in 11 chunks. That is 1,192 arrays of
  1,056 tastes over 32 classes, with several copies per array.
* **EBC B210 -> Guesthouse B210 and Guesthouse B210 -> EBC B210** (RX gain 40 dB): lean A, the modulation, protocol
  and radar subsets of package A. That is 1,399 and 1,342 arrays of 938 tastes over 32 classes, one copy per array.
* All three links carry package A's payloads, which are also the training payloads.
* **Sounding:** each link has 3 captures of 15 `OFDM_x50_peak` frames, CFO-corrected and frame-aligned. They give
  135 channel estimates at 23-29 dB estimate SNR. The links are nearly flat: 50-80 ns RMS delay spread and 1-1.5 dB
  of |H| ripple. The 2026-10-09 library has 250-850 ns and 5-6 dB.

## Pipeline

| step | script | output |
|---|---|---|
| channel library | `extract_channels.py` | `/mnt/hdd/CMAT_channels/POWDER_1023/{all,x310_link,b210_links}`, `index.csv` |
| derived training channels | `make_train_channels.py` | `data/CHANNELS_1009_1023`, `data/CHANNELS_1023_RPHASE` |
| real test sets | `make_real_set.py` | `data/REAL/{x310,ebc_gh,gh_ebc}.npz` |
| training | `train.sh` | `checkpoints/<run>/`, `logs/<run>.log` |
| evaluation | `eval_1023.py` | `results/results.json`, `results/preds_*.npz` (argmax and per-observation class probabilities), `results/test_meta.npz` |
| notebook | `build_notebook.py` -> `compare_1023.ipynb` | `results/figures/*.png` |
| evaluation and notebook after training | `finish_pipeline.sh` | |

`p1023_common.py` imports the class list, source loader and window rule from `../inh_cmat/inh_common.py`. The
synthetic training set is the InH one: `data/P1023_SYNTH` holds per-class links to `../inh_cmat/data/INH_SYNTH`, the
same 4,000 windows per class at native rates.

* **Test windows:** 1024 samples at native rate, up to 8 per array, drawn where the aligned source holds signal. The
  copies of an array are one contiguous sequence.
  * Moran -> USTAR roof: 9,536 windows, median SINR 13.4 dB.
  * EBC -> Guesthouse: 11,192 windows, median 11.1 dB.
  * Guesthouse -> EBC: 10,736 windows, median 8.6 dB.
  * The 2026-10-16 Moran and USTAR sets had 47% and 90% of windows below -10 dB.
* **SINR:** least-squares fit of the aligned source through taps -4..4, against the residual (as for InH and
  2026-10-16). The dataset's `reference_fit_fir9_db` is the same measure over a whole array.
* **Channel mapping:** `--chan_mapping physical`, which samples the measured channel at each window's own bin
  frequencies.

## Models

| model | channels | training AWGN | trained in |
|---|---|---|---|
| `inh_baseline` | none | 0-30 dB | `../inh_cmat` |
| `inh_noaug` | none | none | `../inh_cmat` |
| `inh_phase` | flat, random phase | 0-30 dB | `../inh_cmat` |
| `inh_cmat` | InH lab channels (another site) | 0-30 dB | `../inh_cmat` |
| `ota_cmat` | 2026-10-09 POWDER channels (other links) | 0-30 dB | `../powder_ota_cmat` |
| `ota_cmat_moran`, `ota_cmat_ustar` | 2026-10-09 Moran-link / USTAR-link channels | 0-30 dB | `../powder_ota_cmat` |
| `ota_lowsnr_baseline`, `ota_lowsnr_cmat` | none / 2026-10-09 POWDER channels | -10-30 dB | `../powder_ota_cmat` |
| `p1023_cmat` | 2026-10-23 channels, all three links (135) | 0-30 dB | here |
| `p1023_cmat_x310` | 2026-10-23 Moran -> USTAR roof only (45): the B210 links are unseen | 0-30 dB | here |
| `p1023_cmat_b210` | 2026-10-23 EBC <-> Guesthouse only (90): the X310 link is unseen | 0-30 dB | here |
| `p1023_cmat_both` | 2026-10-09 + 2026-10-23 libraries (261) | 0-30 dB | here |
| `p1023_cmat_rphase` | 2026-10-23 channels, each with 8 random common phases (1,080) | 0-30 dB | here |

Hyperparameters match the earlier runs: 6 layers, slice 64, sequence 16, lr 2e-4, batch 122, up to 120 epochs, and
early stopping at patience 15 with 1% min delta. The random-phase variant exists because each sounding capture has a
single common phase across its frames (CFO-corrected, no phase tracking). The plain library therefore spans only 9
phases.

## Results (2026-10-25)

Accuracy over all windows and at SINR >= 10 dB per link, plus synthetic validation on clean windows:

| model | Moran -> USTAR roof, all | >= 10 dB | EBC -> Guesthouse, all | >= 10 dB | Guesthouse -> EBC, all | >= 10 dB | synthetic val, clean |
|---|---|---|---|---|---|---|---|
| Baseline | 66.6% | 69.1% | 66.2% | 68.7% | 66.4% | 67.6% | 92.6% |
| Baseline, no AWGN | 61.2% | 65.9% | 58.4% | 63.5% | 57.4% | 63.6% | 95.4% |
| Random phase only | **95.3%** | **97.3%** | 94.3% | 97.0% | 93.7% | 98.4% | 94.2% |
| CMAT, InH channels | 94.0% | 97.0% | 92.1% | 96.6% | 92.0% | 98.2% | 93.4% |
| CMAT, 10-09 channels | 83.4% | 86.7% | 80.1% | 93.1% | 83.5% | 95.5% | 84.0% |
| CMAT, 10-09 channels, AWGN -10-30 | 81.2% | 85.5% | 76.8% | 91.5% | 80.7% | 94.7% | 83.8% |
| **CMAT, 10-23 channels** | 94.6% | 96.8% | **94.5%** | 97.1% | 93.5% | 98.2% | 92.0% |
| CMAT, 10-23 X310-link channels | 75.9% | 78.0% | 70.0% | 75.2% | 70.2% | 76.1% | 61.7% |
| CMAT, 10-23 B210-link channels | 91.5% | 94.5% | 94.0% | 97.1% | **94.1%** | 98.4% | 90.8% |
| CMAT, 10-09 + 10-23 channels | 94.9% | **97.4%** | 94.4% | **97.4%** | 93.3% | **98.7%** | 94.1% |
| CMAT, 10-23 channels, random phase | 94.8% | 97.1% | 94.3% | 97.2% | 94.0% | 98.5% | 94.0% |

What the runs show:

* **Higher SNR lifts everything that handles phase.** On 2026-10-16, CMAT with POWDER channels scored 26% on all
  Moran windows and 92% above 0 dB. Here every phase-aware model scores 92-95% on all windows and 97-99% above
  10 dB. The 10-23 CMAT model scores 81-84% at 0-5 dB and 85-94% at 5-10 dB.
* **On these flat links, measured channels add nothing beyond phase.** Random phase only, CMAT with the 10-23
  channels, the 10-23 channels with random phases, and the 10-09 + 10-23 library all land within about 1 point of
  each other on every link. With single seeds, that is a tie. The same-day channels are close to flat (1-1.5 dB
  ripple, 50-80 ns), so their shape carries little the classifier needs.
* **Mismatched selective channels hurt.** CMAT with the 2026-10-09 library scores 80-84% on all windows, 10-14
  points below random phase, and only 84% on clean synthetic validation. That library's 250-850 ns, 5-6 dB-ripple
  channels are nothing like these links. Adding the 10-23 channels to it (`p1023_cmat_both`) recovers fully.
* **Phase coverage matters more than which link the channels come from.**
  * The X310-link library is 3 captures with common phases of 119°, 110° and -52°. The model trained on it reaches
    96% through those channels but only 62% on clean synthetic windows, and 70-76% on every real link, its own
    included.
  * The real windows arrive at a uniformly random phase (notebook section 6).
  * The B210-link library has 6 capture phases. On the X310 link it never saw, it scores 91.5%, 3 points below
    the all-links library.
* **X310 link vs B210 links:** accuracy is the same (93.5-95% on all windows), despite the different receivers and
  the full vs lean package.
* **Remaining errors are the same for every phase-aware model.** They are radar classes on short windows
  (LFM-Repeated and phase-coded pulses called Pulsed-CW or LFM-Single, recall 71-89%) and WiFi-11ax called 5G NR or
  LTE (71-81%). They concentrate below 10 dB.
* **Baselines:** the AWGN-only baseline scores about 67% on every link, and the no-AWGN baseline 57-61%.

Caveats:

* All runs are single seeds, and all five new runs reached the 120-epoch cap.
* The 10-23 library is 9 distinct channels (3 captures per link), each repeated over 15 nearly identical frames.
* The test packages carry the training payloads (package A), so they test the channel and hardware gap, not
  unseen payloads (see the InH A/B analysis).
* Below 10 dB the class mix differs per link. On the X310 link, the modulation and analog classes have no windows
  below 10 dB.
