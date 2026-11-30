# A noise class for the 32-class InH and POWDER models

The 32-class models of `../inh_cmat`, `../powder_ota_cmat`, `../powder1023_cmat` and `../powder1107_cmat` have to name
a waveform for every observation, also when nothing was transmitted in it. This experiment adds a 33rd class, noise,
the way the HCRO noise-class variant did for the six-class models (`~/t-prime-ext/cmat_hcro/make_noise_class.py`). It
does four things:

* cuts real noise windows from the transmitter-silent stretches of the cleaned over-the-air captures;
* labels every observation by itself, so that an observation of a signal window in which the transmitter is silent
  throughout is noise, in training and in test;
* retrains the three models of each environment (Baseline, Baseline + AWGN, CMAT + AWGN) on 33 classes;
* tests them on the signal windows of every test set plus held-out noise windows.

The models were trained twice. The first runs (2026-11-27) labelled every observation with its window's waveform. They
are kept in `v1_window_labels/`. The models in `checkpoints/` and `results/` (2026-11-28) use a label per observation.

The figures and tables are in the report packet: `../report_figures/figures/with_noise_class/` and the `nz_*` files of
`../report_figures/tables/`. Section 8 of `../report_figures/technical_specs.md` has the write-up.

## Data

| what | where |
|---|---|
| cleaned OTA arrays, native sample rate | the four datasets of the 32-class experiments (`nz_common.arrays()` lists every array) |
| source waveform library | `/mnt/hdd/waveform_datasets/wireless_waveforms` |
| channel libraries | `/mnt/hdd/CMAT_channels/{InH,POWDER,POWDER_1023,POWDER_1107}` |
| 32-class synthetic training windows | `../inh_cmat/data/INH_SYNTH` (4,000 windows per class) |
| signal test windows | each experiment's `data/*REAL/*.npz`, used as they are (`nz_common.SETS`) |

## Where the noise comes from

No capture was recorded with the transmitter off, so the noise is taken from the captures themselves, where the
transmitter is silent. Every cleaned array is aligned sample for sample with its source taste, and the tastes keep
their padding and pulse gaps as exact zeros.

### Noise windows

* **Rule.** A 1024-sample window is a noise window when the aligned source is zero over the whole window and over a
  guard on both sides: 10 microseconds or 64 samples, whichever is longer. The guard must lie inside the array,
  because the neighbouring samples belong to other tastes.
* **How much there is.** 8,146 of the 45,243 arrays hold at least one such window. They belong to 19 classes, the
  bursty protocols and the pulsed radar waveforms, at sample rates from 192 kHz to 40 MS/s.
* **Power gate.** The cleaning pipeline restores each taste's source amplitude, so the noise power of an array scales
  with its taste's active RMS. With that removed, the silent windows of one capture at one sample rate agree within a
  few tenths of a dB. A window more than 1.5 dB above its group's median is dropped: 383 of 53,184 candidates, 336 of
  them in the InH captures.
* **Disjoint captures.** In each test set the captures that hold silent windows are put in name order. Every third
  one gives training noise and the others give test noise.
* **Training class:** 1,996 real windows (500 per campaign, 498 where a campaign has three test sets) plus 2,000
  synthetic complex white Gaussian windows.
* **Test noise:** each test set gets as many noise windows as its average waveform class has.

| test set | arrays with silence | captures, training / test noise | candidate windows | over the gate | real training windows | test noise windows |
|---|---|---|---|---|---|---|
| InH package A | 2,379 of 13,778 | 5 / 8 | 13,634 | 111 | 250 | 2,583 |
| InH package B | 233 of 1,611 | 5 / 8 | 5,457 | 225 | 250 | 1,547 |
| POWDER 10-16 Moran TX | 913 of 3,943 | 2 / 4 | 2,751 | 0 | 250 | 986 |
| POWDER 10-16 USTAR TX | 412 of 2,290 | 1 / 2 | 1,792 | 0 | 250 | 572 |
| POWDER 10-23 Moran -> USTAR roof | 209 of 1,192 | 4 / 7 | 1,576 | 0 | 166 | 298 |
| POWDER 10-23 EBC -> Guesthouse | 303 of 1,399 | 1 / 1 | 1,082 | 6 | 166 | 350 |
| POWDER 10-23 Guesthouse -> EBC | 274 of 1,342 | 1 / 1 | 1,007 | 0 | 166 | 336 |
| POWDER 11-07 Moran -> USTAR roof | 1,641 of 9,462 | 30 / 58 | 12,370 | 0 | 166 | 2,366 |
| POWDER 11-07 EBC -> Guesthouse | 954 of 5,494 | 17 / 34 | 7,217 | 31 | 166 | 1,374 |
| POWDER 11-07 Guesthouse -> EBC | 828 of 4,732 | 15 / 29 | 6,298 | 10 | 166 | 1,183 |

The InH training-noise runs are 1, 4, 7, 10-1 and 13. `results/noise_sets.csv` names the training captures of every
set, and `data/REAL/noise_windows.csv` lists every selected window with its array, start sample and power deviation.

**What the windows hold.** They are Gaussian (kurtosis 2.0), and their power does not rise with the TX gain on
11-07, so the transmitter does not leak into them. They are not white:

* InH (N320): flat within 0.4 dB, with a tone at DC and a spur at +14.6 MHz. In a 3.84 MS/s window the DC tone stands
  10 dB above the noise density.
* POWDER 10-16 (B210 at 3375 MHz): the density rises toward the lower band edge, to about 10 dB over the median at
  -13 MHz.
* POWDER 10-23 and 11-07, X310 roof: a 2-3 dB hump around +4 MHz and a spur at -8 MHz.
* POWDER 10-23 and 11-07, B210: a spur at +6 MHz, the receiver's LO offset.
* 40 MS/s windows are band-limited to the 30.72 MS/s capture, so their noise fills 77% of the band.

That is why the training class holds measured noise and not only white noise.

### Transmitter-silent observations of signal windows

* **What they are.** A 1024-sample window gives the classifier two observations of 544 samples, starting at samples
  0 and 480. A signal window was accepted when it held half of its taste's duty cycle, so in a low-duty taste one of
  the two observations can lie entirely in a pulse gap.
* **Rule.** An observation is transmitter-silent when the transmitted samples are zero over all of it. No guard is
  applied.
* **In the test sets:** 12,638 of the 720,328 observations of the signal windows, or 1.8%. At window SINR >= 0 dB
  they are 19.2% of the Pulsed-CW observations, 10.5% of Phase-Coded-Binary, 9.5% of Polyphase-Coded, 9.0% of
  LFM-Repeated, 2.5% of Costas and 1.2% of Bluetooth. `results/silent_observations.csv` lists every one.
* **In the synthetic set:** 4,944 of the 256,000 observations of the waveform windows, 19.7% of Pulsed-CW
  (`results/train_silent_observations.csv`).
* **They hold only noise.** In windows at SINR >= 10 dB their received power is within 0.6 dB of the window's noise
  estimate (1,864 observations, median difference 0.0 dB), also for the 208 that lie within 16 samples of a
  transmitted sample. That is why no guard is used. 48% of them lie closer to a pulse than the guard of a noise
  window allows.
* **Pulse edges stay signal.** 1,923 more observations have the transmitter on for under 5% of their samples. They
  keep their waveform label.

## Labels per observation

Every observation carries its own label. One in which the transmitter is silent throughout is noise, whatever the
waveform of its window.

* **Training and validation.** The loader option `silent_label='noise'` of `TPrimeDataset` (`--silent_label noise`
  in the training script) labels an observation noise when its clean synthetic samples are all zero. The split is
  the one of the first runs, observation for observation.
* **What such an observation holds in training.** A window is augmented and normalised as a whole before the
  observation is cut from it. With AWGN in training a silent observation holds noise at 3 to 30 dB below the
  window's power. In the Baseline it holds zeros.
* **Channel augmentation follows the window.** A waveform window goes through its channel as a whole, silent
  observations included. Only the windows of the noise class skip the channel (`--chan_aug_skip noise`).
* **Class sizes in the synthetic set.** Noise has 12,936 observations: 7,992 from the 3,996 noise windows and the
  4,944 silent ones. A waveform class has 8,000 less its silent ones, down to 6,423 for Pulsed-CW.
* **Test sets.** `active_fraction.py` counts the transmitted samples of every signal observation, and `eval_nz.py`
  labels the silent ones noise. The ten sets then hold 707,690 signal observations and 35,828 noise observations:
  23,190 from noise windows and 12,638 transmitter-silent ones.
* **SINR.** A noise observation has none. `test_meta.npz` keeps the window SINR, the window label (`label_window`)
  and the mask `silent` beside the label per observation.

## Pipeline

| step | script | output |
|---|---|---|
| noise windows, training set | `make_noise_sets.py` | `data/SYNTH33/` (32 class links to the InH synthetic set, plus `noise/`), `data/REAL/noise_<env>_<set>.npz`, `data/REAL/noise_windows.csv`, `results/noise_sets.csv` |
| training | `train.sh` | `checkpoints/nz_*/`, `logs/nz_*.log` |
| transmitter-on share of every signal observation | `active_fraction.py` | `results/active_fraction.npz`, `results/silent_observations.csv`, `results/train_silent_observations.csv` |
| evaluation | `eval_nz.py` | `results/results.json`, `results/preds_nz_*.npz`, `results/preds32_*.npz`, `results/test_meta.npz` |
| everything after training | `finish_pipeline.sh` | |
| figures and tables | `../report_figures/src/make_figures.py --only noise_class`, `make_tables.py --only noise_class` | `../report_figures/figures/with_noise_class/`, `../report_figures/tables/nz_*` |

`nz_common.py` holds the paths, the class list (the 32 waveforms, then `noise`) and the silent-window rule. The scan
in `make_noise_sets.py` reads all 45,243 arrays from the drive and takes about 20 minutes. `eval_nz.py` needs
`results/active_fraction.npz`, so `active_fraction.py` runs before it.

`v1_window_labels/` holds the first runs: checkpoints, logs, split files, predictions and the scripts as they were.
Its checkpoints, logs, split files and `.npz` predictions are not in git.

## Models

Each run is the 32-class run named after the `nz_` prefix with one more class. Hyperparameters, the training AWGN
range (0-30 dB), the channel libraries and the physical channel mapping are unchanged.

| run | name in the packet | channels | used for |
|---|---|---|---|
| `nz_inh_noaug` | Baseline | none, no AWGN | InH and every POWDER campaign |
| `nz_inh_baseline` | Baseline + AWGN | none | InH and every POWDER campaign |
| `nz_inh_cmat` | CMAT + AWGN | InH, 3,453 estimates | InH |
| `nz_ota_cmat` | CMAT + AWGN | POWDER 10-09, 126 estimates | POWDER 10-16 |
| `nz_p1023_cmat` | CMAT + AWGN | POWDER 10-23, 135 estimates | POWDER 10-23 |
| `nz_p1107_cmat` | CMAT + AWGN | POWDER 11-07, 135 estimates | POWDER 11-07 |

The random-phase model and the other ablation models were not retrained. They exist with 32 classes only.

## Evaluation

* **Test sets:** the signal windows of the 32-class test set, in the same order, followed by the set's noise windows.
  The first `n_signal` observations of a set therefore line up with the saved predictions of the 32-class models.
* **Waveform accuracy** is computed over the signal observations, the ones in which the transmitter is on, with
  noise as one more possible wrong answer.
* **Noise observations** are reported separately, as the share called noise, for the noise windows and for the
  transmitter-silent observations.
* **Every model is run on every set,** so `preds_nz_*.npz` also holds each CMAT model on the other environments.
* **The 32-class models on noise:** `preds32_*.npz` holds what the six 32-class counterparts call the noise windows.
  Their calls on the silent observations are in the saved predictions of the 32-class experiments.

## Training

All six runs used the 120-epoch cap and the early-stopping rule of the 32-class runs. Training took 3 h 15 min for the
six runs in parallel on one GPU. The first runs are in brackets.

| run | epochs | best epoch | synthetic validation, own augmentation | noise recall in validation |
|---|---|---|---|---|
| `nz_inh_noaug` | 62, stopped early (74) | 47 (59) | 96.3% clean (95.3%) | 98.1% (96.7%) |
| `nz_inh_baseline` | 120 (120) | 105 (111) | 97.2% with AWGN (95.3%) | 97.6% (95.8%) |
| `nz_inh_cmat` | 120 (120) | 117 (120) | 96.4% with InH channels and AWGN (94.9%) | 96.6% (95.3%) |
| `nz_ota_cmat` | 120 (120) | 120 (119) | 95.8% with 10-09 channels and AWGN (95.3%) | 98.4% (96.5%) |
| `nz_p1023_cmat` | 120 (120) | 115 (113) | 97.5% with 10-23 channels and AWGN (95.3%) | 97.4% (93.9%) |
| `nz_p1107_cmat` | 120 (120) | 119 (119) | 96.9% with 11-07 channels and AWGN (96.0%) | 96.2% (96.1%) |

* **Validation rises with the labels.** In the first runs 1.9% of the validation observations carried a waveform
  label that the observation could not show. Validation recall of Pulsed-CW goes from 81-88% to 99-100% for the five
  models trained with AWGN.
* **Validation noise** is 2,602 observations now: 1,590 from noise windows, as in the first runs, and 1,012
  transmitter-silent ones.
* **Training length.** The 32-class `inh_baseline` run stopped at epoch 79, so the Baseline + AWGN pair differs in
  training length.
* **Seeds.** The training script does not fix a seed, so the two sets of runs differ in the labels and in the random
  initialisation.

## Results

Waveform accuracy at SINR >= 0 dB over the transmitter-on observations, with the 32-class model on the same
observations in brackets, and the share of noise observations that CMAT + AWGN calls noise:

| test set | Baseline | Baseline + AWGN | CMAT + AWGN | noise windows called noise | silent observations called noise |
|---|---|---|---|---|---|
| InH package A | 57.1% (57.9%) | 64.6% (63.3%) | 95.5% (95.5%) | 88.5% | 89.5% |
| InH package B | 55.2% (56.5%) | 58.5% (57.8%) | 84.5% (84.7%) | 90.0% | 79.0% |
| POWDER 10-16 Moran TX | 42.9% (43.1%) | 60.8% (57.5%) | 93.6% (92.4%) | 100.0% | 100.0% |
| POWDER 10-16 USTAR TX | 35.0% (40.2%) | 50.7% (57.5%) | 92.3% (93.8%) | 99.8% | 99.9% |
| POWDER 10-23 Moran -> USTAR roof | 61.5% (62.3%) | 69.0% (67.5%) | 96.3% (95.9%) | 85.6% | 90.3% |
| POWDER 10-23 EBC -> Guesthouse | 59.5% (60.2%) | 69.2% (67.3%) | 96.6% (96.3%) | 99.6% | 99.3% |
| POWDER 10-23 Guesthouse -> EBC | 60.2% (60.0%) | 69.7% (67.8%) | 95.9% (95.5%) | 97.6% | 97.8% |
| POWDER 11-07 Moran -> USTAR roof | 59.4% (59.5%) | 67.8% (66.3%) | 96.0% (96.0%) | 71.5% | 84.7% |
| POWDER 11-07 EBC -> Guesthouse | 53.7% (55.0%) | 65.2% (63.8%) | 94.8% (94.6%) | 98.9% | 98.5% |
| POWDER 11-07 Guesthouse -> EBC | 55.3% (56.7%) | 66.3% (64.4%) | 95.9% (95.6%) | 95.0% | 97.6% |
| InH, both packages | 56.5% (57.4%) | 62.5% (61.4%) | 91.8% (91.9%) | 89.0% | 89.2% |
| POWDER, all days | 57.4% (58.0%) | 67.2% (65.6%) | 95.7% (95.5%) | 89.2% | 94.6% |
| all ten test sets | 56.9% (57.7%) | 64.8% (63.5%) | 93.7% (93.7%) | 89.2% | 93.3% |

The 32-class values in brackets are over the transmitter-on observations, so they are slightly above the values of the
32-class experiments, which also count the silent observations under their window's waveform.

What the results show:

* **The noise class costs no waveform accuracy.** CMAT + AWGN moves by -0.2 to +1.2 points on nine sets and by -1.6
  points on the small 10-16 USTAR set, which has 1,347 observations in 5 classes.
* **All three models learn the noise class.** Over the ten sets they call 94.8%, 92.5% and 90.6% of the 35,828 noise
  observations noise. Noise windows never pass through a channel in training.
* **The noise class replaces a fallback label.** Each 32-class model names most noise observations with one waveform:
  WiFi-11ax for Baseline (81-96%), Pulsed-CW for the AWGN-trained models (71-91%), and FHFM and Pulsed-CW about
  equally for the 10-16 CMAT model.
* **Signal observations called noise:** 0.2-1.4% at SINR >= 0 dB with CMAT + AWGN. Half of the signal observations
  are called noise at -8.2 dB SINR on InH and -5.8 dB on POWDER with CMAT + AWGN, and at about -1 dB with Baseline.
* **No waveform loses to the noise class.** Pulsed-CW recall is 98.2% with 32 classes and 97.4% with 33. WiFi-11ax is
  called noise most often, for 4.4% of its observations.
* **Where noise is missed:** 40 MS/s windows, whose noise is band-limited to the 30.72 MS/s capture (65% recognised
  with CMAT + AWGN), the X310 roof receiver at 30.72 MS/s (39%), and InH windows at 1.92 to 3.84 MS/s, where
  CMAT + AWGN calls 16-21% DSB-AM because of the tone at DC. Up to 20 MS/s the recall is 95.5%.

### What labelling per observation changed

Waveform accuracy at SINR >= 0 dB with CMAT + AWGN, and its noise recall:

| test sets | first runs, window labels | first runs, observation labels | retrained, observation labels | silent called noise, first / retrained | noise windows called noise, first / retrained |
|---|---|---|---|---|---|
| InH, both packages | 90.6% | 91.5% | 91.8% | 92.2% / 89.2% | 92.0% / 89.0% |
| POWDER, all days | 95.0% | 96.1% | 95.7% | 94.6% / 94.6% | 91.2% / 89.2% |
| all ten test sets | 92.8% | 93.8% | 93.7% | 94.0% / 93.3% | 91.5% / 89.2% |

* **The scoring changed the numbers.** Under window labels a model that calls a silent observation noise is counted
  wrong. Counting those observations as noise raises CMAT + AWGN by 1.0 point over the ten sets, and by 1.6 to 2.4
  points on the 10-23 links.
* **Retraining barely moved the waveform accuracy.** With the same labels the retrained CMAT + AWGN models are less
  than 0.1 point from the first runs over the ten sets, and -0.8 to +2.4 points per set. The first runs already
  called 94% of the silent observations noise: their training split held 5,570 observations of noise windows against
  3,435 silent observations spread over 18 waveform labels.
* **Noise windows called noise** went from 91.5% to 89.2% with CMAT + AWGN and rose by 1.0 point with each baseline.
  The CMAT + AWGN loss is on the X310 link of 11-07 and on InH.
* **Pulsed-CW.** With window labels the noise class seemed to cost Pulsed-CW 17 points: 96.0% with 32 classes
  against 78.7% with 33. With observation labels it is 98.2% against 97.4%. The 32-class models call 81-84% of the
  silent observations Pulsed-CW, which counted as correct for the Pulsed-CW windows.
* **Weak signals are called noise slightly sooner** after retraining: the SINR at which half of the signal
  observations are called noise is 0.2 to 1.7 dB higher for all three models.
* **The 32-class experiments still score window labels.** Leaving the silent observations out moves their pooled
  CMAT + AWGN accuracy at SINR >= 0 dB from 92.9% to 93.7%.

The table `nz_observation_labels_effect` of the packet has all three models and every test set.

### Caveats

* **One training run per model.** A difference of 1-2 points from the 32-class model, or between the two sets of
  33-class runs, is within what a second seed could move. On InH package B, QPSK recall with CMAT + AWGN is 76.8%
  with the 32-class run, 29.8% with the first 33-class run and 84.3% with the retrained one, and no QPSK observation
  is called noise.
* **X310 noise at full band is unstable.** The first 11-07 CMAT run recognised 57% of the X310 noise windows of 11-07
  at 30.72 MS/s and the retrained run recognises 34%. The six retrained models range from 26% to 96% on the same
  windows. The training set holds 93 measured windows of this kind.
* **The noise comes from the test captures.** Test and training noise are from different captures of the same
  receivers, sites and days, so the results are for known receivers.
* **No guard around a pulse** for the silent observations. Their power matches the noise estimate within 0.6 dB at
  SINR >= 10 dB.
* **1,996 real training windows, not 2,000,** because three test sets share 500 windows in two campaigns.
* **Low-SINR signal observations keep their waveform label,** so the all-observation accuracy of a noise-class model
  is lower than that of its 32-class counterpart and the two are not comparable.
