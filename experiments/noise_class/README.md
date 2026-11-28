# A noise class for the 32-class InH and POWDER models

The 32-class models of `../inh_cmat`, `../powder_ota_cmat`, `../powder1023_cmat` and `../powder1107_cmat` have to name
a waveform for every window, also when nothing was transmitted. This experiment adds a 33rd class, noise, the way the
HCRO noise-class variant did for the six-class models (`~/t-prime-ext/cmat_hcro/make_noise_class.py`). It does three
things:

* cuts real noise windows from the transmitter-silent stretches of the cleaned over-the-air captures;
* retrains the three models of each environment (Baseline, Baseline + AWGN, CMAT + AWGN) on 33 classes;
* tests them on the unchanged signal windows of every test set plus held-out noise windows.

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

No capture was recorded with the transmitter off, so the noise is taken from the test captures themselves.

* **Transmitter-silent windows.** Every cleaned array is aligned sample for sample with its source taste, and the
  tastes keep their padding and pulse gaps as exact zeros. A 1024-sample window is a noise window when the aligned
  source is zero over the whole window and over a guard on both sides: 10 microseconds or 64 samples, whichever is
  longer. The guard must lie inside the array, because the neighbouring samples belong to other tastes.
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

## Pipeline

| step | script | output |
|---|---|---|
| noise windows, training set | `make_noise_sets.py` | `data/SYNTH33/` (32 class links to the InH synthetic set, plus `noise/`), `data/REAL/noise_<env>_<set>.npz`, `data/REAL/noise_windows.csv`, `results/noise_sets.csv` |
| training | `train.sh` | `checkpoints/nz_*/`, `logs/nz_*.log` |
| evaluation | `eval_nz.py` | `results/results.json`, `results/preds_nz_*.npz`, `results/preds32_*.npz`, `results/test_meta.npz` |
| evaluation, figures and tables after training | `finish_pipeline.sh` | |
| transmitter-on share of every signal observation | `active_fraction.py` | `results/active_fraction.npz`, `results/train_silent_observations.csv` |
| figures and tables | `../report_figures/src/make_figures.py --only noise_class`, `make_tables.py --only noise_class` | `../report_figures/figures/with_noise_class/`, `../report_figures/tables/nz_*` |

`nz_common.py` holds the paths, the class list (the 32 waveforms, then `noise`) and the silent-window rule. The scan
in `make_noise_sets.py` reads all 45,243 arrays from the drive and takes about 20 minutes.

## Models

Each run is the 32-class run named after the `nz_` prefix with one more class. Hyperparameters, the training AWGN
range (0-30 dB), the channel libraries and the physical channel mapping are unchanged. The noise class never goes
through a channel (`--chan_aug_skip noise`), because receiver noise is added after the channel.

| run | name in the packet | channels | used for |
|---|---|---|---|
| `nz_inh_noaug` | Baseline | none, no AWGN | InH and every POWDER campaign |
| `nz_inh_baseline` | Baseline + AWGN | none | InH and every POWDER campaign |
| `nz_inh_cmat` | CMAT + AWGN | InH, 3,453 estimates | InH |
| `nz_ota_cmat` | CMAT + AWGN | POWDER 10-09, 126 estimates | POWDER 10-16 |
| `nz_p1023_cmat` | CMAT + AWGN | POWDER 10-23, 135 estimates | POWDER 10-23 |
| `nz_p1107_cmat` | CMAT + AWGN | POWDER 11-07, 135 estimates | POWDER 11-07 |

The random-phase model and the other ablation models were not retrained.

## Evaluation

* **Test sets:** the signal windows of the 32-class test set, in the same order, followed by the set's noise windows.
  The first `n_signal` observations of a set therefore line up with the saved predictions of the 32-class models.
* **Waveform accuracy** is computed over signal windows only, with noise as one more possible wrong answer.
* **Noise windows** have no SINR. They are reported separately, as the share called noise.
* **Every model is run on every set,** so `preds_nz_*.npz` also holds each CMAT model on the other environments.
* **The 32-class models on noise:** `preds32_*.npz` holds what the six 32-class counterparts call the noise windows.
* **Signal observations with a silent transmitter:** `active_fraction.py` marks the signal observations in which
  the aligned source is zero throughout. They keep their waveform label in every score. The tables
  `nz_transmitter_silent_observations`, `nz_vs_32_classes_transmitter_on` and `nz_low_duty_classes` report them
  separately.

## Training

All six runs used the 120-epoch cap and the early-stopping rule of the 32-class runs. Training took 3 h 20 min for the
six runs in parallel on one GPU.

| run | epochs | best epoch | synthetic validation, own augmentation | noise recall in validation |
|---|---|---|---|---|
| `nz_inh_noaug` | 74, stopped early | 59 | 95.3% clean | 96.7% |
| `nz_inh_baseline` | 120 | 111 | 95.3% with AWGN | 95.8% |
| `nz_inh_cmat` | 120 | 120 | 94.9% with InH channels and AWGN | 95.3% |
| `nz_ota_cmat` | 120 | 119 | 95.3% with 10-09 channels and AWGN | 96.5% |
| `nz_p1023_cmat` | 120 | 113 | 95.3% with 10-23 channels and AWGN | 93.9% |
| `nz_p1107_cmat` | 120 | 119 | 96.0% with 11-07 channels and AWGN | 96.1% |

The 32-class `inh_baseline` run stopped at epoch 79, so the Baseline + AWGN pair differs in training length.

## Results

Waveform accuracy at SINR >= 0 dB, with the 32-class model on the same observations in brackets, and the share of
noise windows called noise:

| test set | Baseline | Baseline + AWGN | CMAT + AWGN | noise called noise, CMAT + AWGN |
|---|---|---|---|---|
| InH package A | 57.3% (57.0%) | 64.2% (62.8%) | 94.4% (94.5%) | 90.8% |
| InH package B | 56.4% (56.4%) | 58.5% (57.7%) | 83.0% (84.6%) | 94.1% |
| POWDER 10-16 Moran TX | 42.4% (43.1%) | 58.2% (57.5%) | 94.0% (92.3%) | 99.3% |
| POWDER 10-16 USTAR TX | 34.3% (39.9%) | 56.7% (56.9%) | 89.0% (92.9%) | 99.0% |
| POWDER 10-23 Moran -> USTAR roof | 61.2% (61.3%) | 68.3% (66.6%) | 94.1% (94.6%) | 86.7% |
| POWDER 10-23 EBC -> Guesthouse | 59.0% (58.7%) | 67.7% (66.4%) | 93.9% (94.7%) | 96.9% |
| POWDER 10-23 Guesthouse -> EBC | 59.0% (58.7%) | 67.9% (66.8%) | 93.6% (94.0%) | 94.9% |
| POWDER 11-07 Moran -> USTAR roof | 59.4% (58.8%) | 67.5% (65.8%) | 95.7% (95.2%) | 79.5% |
| POWDER 11-07 EBC -> Guesthouse | 54.4% (54.8%) | 65.1% (63.6%) | 94.9% (94.2%) | 97.9% |
| POWDER 11-07 Guesthouse -> EBC | 55.8% (56.6%) | 66.1% (64.3%) | 96.2% (95.4%) | 94.5% |
| InH, both packages | 57.0% (56.8%) | 62.3% (61.1%) | 90.6% (91.2%) | 92.0% |
| POWDER, all days | 57.4% (57.4%) | 66.6% (65.1%) | 95.0% (94.7%) | 91.2% |

What the results show:

* **The noise class costs no waveform accuracy.** CMAT + AWGN moves by -1.6 to +1.6 points on nine sets and by -4.0
  points on the small 10-16 USTAR set, which has 1,360 observations in 5 classes.
* **All three models learn the noise class about equally:** over the ten sets they call 92.4%, 90.2% and 91.5% of
  the noise windows noise. Noise never passes through a channel in training.
* **The noise class replaces a fallback label.** Each 32-class model names 58-95% of the noise windows with one
  waveform: WiFi-11ax for Baseline, Pulsed-CW for the AWGN-trained models, and FHFM for the 10-16 CMAT model.
* **Signal windows called noise:** 0.2-2.6% at SINR >= 0 dB with CMAT + AWGN. Half of the signal windows are called
  noise at -8.7 dB SINR on InH and -6.8 dB on POWDER with CMAT + AWGN, and at about -1 dB with Baseline.
* **Where noise is missed:** 40 MS/s windows, whose noise is band-limited to the 30.72 MS/s capture (64% recognised
  with CMAT + AWGN), the X310 roof receiver at 30.72 MS/s (60%), and InH windows at 1.92 to 3.84 MS/s, where
  CMAT + AWGN calls 7-10% DSB-AM because of the tone at DC. Up to 20 MS/s the recall is 96%.

### Signal observations with a silent transmitter

One class loses recall with the noise class: Pulsed-CW goes from 96.0% to 79.9% with CMAT + AWGN. The cause is in the
test sets, not in the models.

* **What they are.** A 1024-sample window gives two observations of 544 samples, starting at samples 0 and 480. A
  window was accepted when it held half of its taste's duty cycle, so in a low-duty taste one observation can lie
  entirely in a pulse gap.
* **How many.** 12,638 of the 720,328 signal observations, or 1.8%. At SINR >= 0 dB they are 19.2% of the Pulsed-CW
  observations, 10.5% of Phase-Coded-Binary, 9.5% of Polyphase-Coded, 9.0% of LFM-Repeated, 2.5% of Costas and 1.2%
  of Bluetooth.
* **What the models call them.** The 33-class models call 94-97% of them noise. The AWGN-trained 32-class models
  called 81-84% of them Pulsed-CW, which counted as correct for the Pulsed-CW windows.
* **Without them.** On the observations with the transmitter on, CMAT + AWGN scores 93.8% with 33 classes and 93.7%
  with 32 over the ten sets, Pulsed-CW recall is 98.6% and 98.2%, and 0.3% of the observations are called noise.
* **The synthetic set has them too:** 4,944 of its 256,000 waveform observations, 19.7% of Pulsed-CW
  (`results/train_silent_observations.csv`). With AWGN in training they are noise-only examples under a waveform
  label. They were left as they are in training and in test. Labelling them noise, or leaving them out, needs new
  training runs.

### Caveats

* **One training run per model.** A difference of 1-2 points from the 32-class model is within what a second seed
  could move. On InH package B, QPSK recall differs by 47 points between the 32-class and the 33-class CMAT run, and
  no QPSK window is called noise.
* **The noise comes from the test captures.** Test and training noise are from different captures of the same
  receivers, sites and days, so the results are for known receivers.
* **1,996 real training windows, not 2,000,** because three test sets share 500 windows in two campaigns.
* **Low-SINR signal windows keep their waveform label,** so the all-window accuracy of a noise-class model is lower
  than that of its 32-class counterpart and the two are not comparable.
