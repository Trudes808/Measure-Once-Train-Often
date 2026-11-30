# Technical specifications: CMAT on HCRO, InH and POWDER

This packet collects the figures and result tables of the channel-measurement-augmented training (CMAT) experiments in
three environments: the HCRO field site, the indoor lab (InH) and the POWDER outdoor testbed. This document describes
each environment, what changes between them, what makes each one hard, and the results.

Every figure and table is generated from saved predictions. The six noise-class models of section 8 were trained for
the packet on 2026-11-27 and trained again on 2026-11-28 with a label for each observation. Every other model is as
its experiment left it: none was retrained or re-evaluated.

Contents:

1. [What is in the packet](#1-what-is-in-the-packet)
2. [Method shared by all environments](#2-method-shared-by-all-environments)
3. [The environments side by side](#3-the-environments-side-by-side)
4. [HCRO](#4-hcro)
5. [InH](#5-inh)
6. [POWDER](#6-powder)
7. [Results across environments](#7-results-across-environments)
8. [Noise-class models](#8-noise-class-models)
9. [Figure index and suggested captions](#9-figure-index-and-suggested-captions)
10. [Table index](#10-table-index)
11. [Caveats that apply to every number](#11-caveats-that-apply-to-every-number)
12. [Facts the records do not hold](#12-facts-the-records-do-not-hold)
13. [Regenerating the packet](#13-regenerating-the-packet)
14. [Appendix: full tables](#14-appendix-full-tables)

## 1. What is in the packet

| path | contents |
|---|---|
| `figures/cross_environment/` | 5 figures that put every test set side by side |
| `figures/hcro/`, `figures/inh/`, `figures/powder/` | 6, 10 and 22 figures for the three environments |
| `figures/powder/all_days/` | 9 figures that pool the POWDER campaigns of the 32-class family (section 6.6) |
| `figures/with_noise_class/` | 30 figures for the models with a noise class (section 8), in `cross_environment/`, `hcro/`, `inh/`, `powder/` and `powder/all_days/` |
| `figure_data/` | the plotted numbers of each figure, one CSV per figure |
| `tables/` | every result table as `.csv` (raw values, accuracies as fractions), `.tex` (a booktabs `tabular`) and `.md` |
| `src/` | the scripts that generate all of the above |
| `technical_specs.md` | this document |

Each figure is a vector PDF and a 300 dpi PNG with the same name. The figures are sized for a two-column paper: 7.16 in
wide for the text width or 3.5 in for one column, with 7-8 pt text and embedded TrueType fonts. The six example-window
figures are PNG only, because they are copied from the campaign notebooks.

### 1.1 Model names

Every figure and table in the packet uses these names.

| name | training data |
|---|---|
| **Baseline** | synthetic windows only: no AWGN and no channel |
| **Baseline + AWGN** | synthetic windows plus AWGN |
| **Random phase + AWGN** | synthetic windows through a flat channel with a random common phase, plus AWGN. An ablation, trained for the 32-class models only |
| **CMAT + AWGN** | synthetic windows through measured channels of the test environment, plus AWGN |

A variant is named by what it changes, for example "CMAT + AWGN, InH channels" for a CMAT model trained with another
site's library. Section 14.1 lists every model with its run name, channel library, AWGN range and best epoch.

The noise-class models of section 8 keep the three names Baseline, Baseline + AWGN and CMAT + AWGN. Their figures and
tables are kept apart: every file name starts with `nz_`, and the figures are in `figures/with_noise_class/`.

The experiment notebooks and READMEs use older names. The mapping is:

| this packet | `cross_env/compare_all.ipynb` | per-experiment notebooks and READMEs |
|---|---|---|
| Baseline | Baseline | "No augmentation" (HCRO), "Baseline, no AWGN" (InH, POWDER) |
| Baseline + AWGN | Baseline + AWGN | "Baseline" |
| Random phase + AWGN | Random phase only | "Random phase only" |
| CMAT + AWGN | CMAT + AWGN | "CMAT", "CMAT, POWDER channels", "CMAT, 10-23 channels" |

So a curve labelled "Baseline" in an older notebook figure is the model this packet calls Baseline + AWGN.

### 1.2 Conventions

* **Accuracy counts transformer observations.** Each 1024-sample window gives two observations (section 2.1).
* **SNR >= 0 dB is the common comparison point.** The SNR measure differs by environment (section 2.5), so the
  threshold is comparable within a model family and only roughly comparable across families.
* **Accuracy-vs-SNR plots** use 5 dB bins from -10 to 25 dB, drawn at the bin centres. Bins with fewer than 200
  observations are left out.
* **Campaigns are named by capture date.** "POWDER 10-23" is the POWDER campaign captured on 2026-10-23.
* **Noise observations have no SNR.** For the noise-class models, "waveform accuracy" is computed over signal
  observations only, with noise as one more possible wrong answer. Noise observations are reported separately, as the
  share called noise.
* **Section 8 labels each observation. Sections 4 to 7 label each window.** In 1.8% of the observations of the
  32-class test sets the transmitter is silent for the whole observation, because a low-duty taste has a pulse gap
  there. The noise-class models of section 8 are trained and scored with these observations labelled noise. The
  32-class results of sections 5 to 7 are as their experiments left them: every observation carries its window's
  waveform. Section 8.5 gives the size of the difference.
* **Every model is one training run** with one seed.

## 2. Method shared by all environments

### 2.1 Classifier and input

The classifier is the T-PRIME transformer from the `hcro` branch of `t-prime-ext`, with the same settings in every
experiment.

| item | value |
|---|---|
| input window | 1024 complex samples, RMS-normalised |
| observation | 16 slices of 64 samples with 50% overlap, which spans 544 samples. I and Q are interleaved, so a slice is a 128-value token |
| observations per window | 2, at sample offsets 0 and 480 |
| encoder | layer normalisation, positional encoding, 6 transformer encoder layers with 8 heads, model width 128 |
| head | flatten, linear to 128, ReLU, dropout 0.5, linear to the classes, log-softmax |
| optimiser | Adam, learning rate 2e-4, batch 122, negative log-likelihood loss, learning rate reduced on plateau down to 1e-5 |
| schedule | up to 120 epochs, early stopping with patience 15 and a 1% minimum improvement in validation loss |
| split | 70% of the synthetic windows for training and 20% for validation. T-PRIME sets the other 10% aside as a calibration split, which is not used here |

One HCRO run differs: the CMAT model of the noise-class variant ran up to 300 epochs with patience 40 and a 0.2%
minimum improvement, after its first run stopped early at epoch 62.

There are two model families, set by the synthetic training set:

* **Six-class family** (HCRO and POWDER 10-09): 5G NR, LoRa, NB-IoT, OFDM, SSM and Zigbee, 10,000 windows per class at
  30.72 MS/s.
* **32-class family** (InH and POWDER 10-16, 10-23, 11-07): the 32 waveforms of section 14.2, 4,000 windows per class at
  each waveform's native sample rate.

Each family has a variant with a noise class. For the six-class family it replaces OFDM (section 4.2). For the
32-class family it is added as a 33rd class (section 8).

### 2.2 Training pipeline

For each training window the loader applies, in this order:

1. **Channel** (CMAT and Random phase + AWGN only): one estimate drawn at random from the channel library, applied in
   the frequency domain (section 2.4).
2. **AWGN** (every model except Baseline): the SNR is drawn uniformly in dB from the training range, relative to the
   signal power after the channel.
3. **RMS normalisation** of the 1024-sample window.

The training AWGN range is 5-30 dB for the six-class family and 0-30 dB for the 32-class family. A few ablation models
use -10 to 30 dB or 5 to 30 dB and are named accordingly.

### 2.3 Channel sounding and estimation

Every library comes from the same sounding waveform: the MathWorks OFDM example frame (BWIndex 5).

| item | value |
|---|---|
| frame | FFT 2048, cyclic prefix 512, 15 symbols, 38,400 samples, 1.25 ms at 30.72 MS/s |
| used subcarriers | 1,200 at 15 kHz spacing, which covers 18 MHz |
| known symbols | symbol 0 is the sync symbol, symbol 1 the reference, and the transmitter loops one known frame |
| estimate format | one `.mat` file per estimate, key `chanEstCurrent`, 1,200 complex values in ascending frequency, DC excluded |

The InH and POWDER libraries use the Python receiver in `experiments/common/ofdm_sounding.py`:

1. Carrier frequency offset from the cyclic prefix, refined with the frame period. Frame timing from correlation with
   the known frame, with the strongest path at delay 0.
2. A least-squares estimate over 13 known symbols of each frame, with each symbol's common phase aligned first.
3. Delay-domain denoising: impulse-response taps outside [-16, 256) samples are set to zero.
4. Scaling to unit mean power, which removes the path gain.
5. An estimate is kept if its SNR after denoising is at least 10 dB.

The HCRO library is older. It was extracted with the MATLAB CMAT code, which uses the reference symbol only. Its
estimates are not denoised and not scaled to unit power. That is harmless for training, because AWGN is set relative
to the post-channel power and every window is RMS-normalised.

### 2.4 Applying a measured channel to a training window

Two mappings from the 1,200-subcarrier estimate to a 1024-sample window exist in the code.

* **Original FFT mapping** (`apply_channel_via_fft`, the published CMAT code). It places subcarrier *n* on FFT bin *n*
  of the window, whatever the window's sample rate. That is exact for windows at 15.36 MS/s. At 30.72 MS/s the bins
  are 30 kHz apart, so the 15 kHz response is stretched 2x in frequency and every delay is halved. The code also
  selected the centre bins one bin off, which shifted every augmented window by -30 kHz. That shift is fixed in all
  runs reported here.
* **Physical mapping** (`--chan_mapping physical`). It samples the estimate at each FFT bin's true frequency,
  m x fs / 1024, and holds the edge values beyond the sounded +-9 MHz. It reads the window's sample rate from the
  training file, so a narrowband window sees an almost flat slice of the channel and a wideband window sees the
  measured selectivity.

The HCRO models use the original mapping with the shift fixed. The InH and POWDER models use the physical mapping. The
InH and POWDER 10-09 experiments also trained an original-mapping model for comparison (sections 5.4 and 6.2).

### 2.5 SNR measures

| measure | used for | definition |
|---|---|---|
| wideband SNR against the noise floor | HCRO | 10 log10(P / floor - 1) for a window of power P over the full 30.72 MHz. The floor is one global receiver noise level, about -70.6 dB per window. Values are clipped at -30 dB |
| SINR from a 9-tap fit | InH, POWDER 10-16, 10-23, 11-07 | the received window is fitted by least squares with a 9-tap FIR (taps -4 to 4) applied to the aligned source. SINR is the power of the fitted part over the power of the residual |
| applied AWGN level | POWDER 10-09 emulated set | the SNR set when the test window was built, on a grid from -10 to 25 dB in 5 dB steps |
| wideband SNR from frame consistency | POWDER 10-09 real OFDM | window power against the capture's noise floor, measured from the difference between repeated frames |

Three things follow:

* **The 9-tap SINR counts more than noise.** Interference, distortion and timing error all go to the residual. A fit to
  pure noise reads about -20.5 dB, so readings near -20 dB mean no detectable signal.
* **The HCRO measure is wideband.** A narrowband signal such as SSM (86 kHz) can be strong in its own band and still
  read a low wideband SNR, because the noise of the full 30.72 MHz counts against it.
* **The HCRO floor is global.** Floors differ by up to about 2 dB between captures.

### 2.6 Test windows

* **HCRO:** windows are drawn uniformly at random from each class's cut segments, with the class budget split evenly
  over its segments.
* **32-class sets:** each received array is aligned sample for sample with its source waveform. A window is used only
  where the aligned source holds signal: its active fraction must be at least half the waveform's duty cycle. This
  excludes padding and radar dead time. The same rule selects the synthetic training windows.

## 3. The environments side by side

### 3.1 What each environment is

| | HCRO | InH | POWDER 10-09 | POWDER 10-16 | POWDER 10-23 | POWDER 11-07 |
|---|---|---|---|---|---|---|
| setting | outdoor field site: two fixed transmit sites, a gate position and drive captures | indoor lab, 13 geometries | outdoor testbed, B210 nodes at four sites | same nodes | three links, one with a rooftop X310 receiver | the same three links |
| carrier | about 915 MHz, 905-925 MHz recorded | 915 MHz | 3375 MHz | 3375 MHz | 3383 MHz | 3383 MHz |
| transmitter | not recorded | USRP at 30.72 MS/s | B210, TX gain 80 | B210, TX gain 80 | B210, TX gain 80 dB | B210, TX gain swept from 40 to 75 dB |
| receiver | USRP X410, 30.72 MS/s | USRP N320, 122.88 MS/s, RX gain 30 dB | B210, 30.72 MS/s, RX gain 50 | B210, RX gain 40 | X310 with RX gain 25 dB, and B210 with RX gain 40 dB | same as 10-23 |
| links | S2 and S5 fixed sites, gate, mobile | 2.2 m, 3.9 m and 9.1 m, LOS and NLOS, reflectors, blockage, one moving run | Moran to USTAR, EBC, Guesthouse; USTAR to Moran, EBC, Guesthouse | Moran to Guesthouse, USTAR; USTAR to Moran, EBC | Moran to USTAR roof; EBC to Guesthouse; Guesthouse to EBC | same as 10-23 |
| transmitted | six waveforms in TX packages | 32 classes: package A with 1,060 tastes, package B with 124 tastes of 25 classes | the OFDM sounding frame only | lean A, a subset of package A | package A on the X310 link, lean A on the B210 links | package A on all links, at each gain |
| payloads against training | the synthetic set is cut from the transmitted files | A: the training payloads. B: independent payloads | the synthetic OFDM frame | training payloads | training payloads | training payloads |
| window sample rate | 30.72 MS/s | native rate per taste, 96 kHz to 40 MS/s | 30.72 MS/s | native | native | native |
| channel sounding | one mobile OFDM capture at the site, left out of the test set | a 533-frame OFDM header at the start of every capture | the campaign itself | none: it uses the 10-09 library, one week older | 3 captures of 15 frames per link, same day | 3 captures of 15 frames per link, at TX gain 80 dB |
| channel mapping in CMAT | original FFT mapping, shift fixed | physical | physical | physical | physical | physical |
| training AWGN | 5-30 dB | 0-30 dB | 5-30 dB | 0-30 dB | 0-30 dB | 0-30 dB |
| model family | six-class | 32-class | six-class | 32-class | 32-class | 32-class |

A "taste" is one configuration of a waveform class: one modulation order, bandwidth, sample rate and frame format.

### 3.2 Test sets

{{table:test_sets @@ cols=test set;receiver;classes;observations;median SNR, dB;SNR p10, dB;SNR p90, dB;share at SNR ≥ 0 dB;SNR measure}}

Figure: `figures/cross_environment/snr_by_test_set`.

### 3.3 Measured channels

{{table:channel_libraries @@ where=link or run~^(all|mobile) @@ cols=library;estimates;captures;estimate SNR, dB;RMS delay spread, ns;delay spread p10, ns;delay spread p90, ns;std of |H|, dB}}

* **RMS delay spread** is computed over the taps within 25 dB of the strongest. It includes the transmit and receive
  filters, about 30 ns in the lab. In the 10-09 library the estimate noise reaches into that 25 dB range and inflates
  the value.
* **Standard deviation of |H|** is taken across the 1,200 subcarriers, in dB. It measures how frequency-selective a
  response is. For HCRO it also contains estimation noise, because those estimates are not denoised.
* **A capture** is one continuous sounding recording. Estimates from one capture are close to copies of each other, so
  the number of captures says more about a library's diversity than the number of estimates.

Per-run and per-link rows are in `tables/channel_libraries`. Figure: `figures/cross_environment/channel_libraries`.

### 3.4 What changes between the environments

1. **Propagation.** HCRO, InH and the POWDER 10-23 and 11-07 links are close to flat over 18 MHz: 36-66 ns median delay
   spread. The POWDER 10-09 links are strongly selective: 267-856 ns per link, with notches 10-20 dB deep.
2. **SNR regime.** InH and POWDER 10-23 sit mostly above 5 dB. In POWDER 10-16, 89% of Moran windows and 96% of
   USTAR windows are below 0 dB. The 11-07 sweep covers a median of -16 to 16 dB by design. HCRO spans -8 to 25 dB, but
   each capture sits at one level.
3. **Hardware.** Four receiver types: X410, N320, B210 and X310. Two carrier bands: 915 MHz and 3.4 GHz.
4. **Waveform set.** Six classes at one sample rate for HCRO and POWDER 10-09. 32 classes at native rates from 96 kHz
   to 40 MS/s for the rest.
5. **Payloads.** Only InH package B tests payloads the models never saw.
6. **Where the CMAT channels come from.** The same capture session (InH), the same day and links (10-23, 11-07), the
   same site from one separate mobile capture (HCRO), or the same links a week earlier (10-16).
7. **How many distinct channels the library holds.** 26 captures over 13 geometries in the lab, against 9 captures
   and 8 to 9 carrier phases for each of the 10-23 and 11-07 libraries.
8. **Ground truth quality.** InH and POWDER arrays are aligned with their source. In POWDER 10-16 most USTAR slots are
   placed by schedule inference and read as noise. HCRO labels are cut segments of whole captures.

### 3.5 What makes each environment hard

| environment | what only this one has | main difficulty |
|---|---|---|
| HCRO | field transmitters in the 915 MHz ISM band with ambient interference, and a channel library from one drive capture | few captures, each at a fixed SNR; wideband classes that look alike; narrowband classes that fill under 1% of the window bandwidth |
| InH | 13 controlled geometries with a sounding header in every capture, 32 classes at native rates, and a second package with unseen payloads | carrier phase; payload memorisation; applying one 18 MHz channel measurement to windows from 96 kHz to 40 MS/s |
| POWDER 10-09 | sounding only, on strongly selective links | no multi-class data, weak links, transmitter distortion, and only 36 usable training estimates from 2 links |
| POWDER 10-16 | 32-class data over those selective links | very low SNR, no same-day sounding, and schedule-inferred labels |
| POWDER 10-23 | high-SNR 32-class data with same-day sounding on two receiver types | flat links whose library holds few distinct channels and phases |
| POWDER 11-07 | the same package at eight transmit gains | most windows below 5 dB; the same content repeats at every gain |

## 4. HCRO

Source: `~/t-prime-ext/cmat_hcro` (scripts and notebooks), `~/t-prime-ext/results/hcro_final`, `hcro_noaug` and
`hcro_noise`. Data notes: `/mnt/ssd/x410_recordings/CleanedData/README.md`.

### 4.1 Site and captures

* **Receiver:** USRP X410 at 30.72 MS/s, centred near 915 MHz. The test waveforms occupy 905-925 MHz.
* **Transmit sites:** two fixed sites, labelled S2 (SSM1) and S5 (SSM2) in the capture notes, plus a gate position
  with weak signals and three drive captures of OFDM.
* **Captures:** 13 parent recordings. The test set uses 63 cut segments from 10 of them. The notes of one group of S2
  segments put the receiver about 10 m from the transmitter, moving out to about 50 m.
* **Transmissions:** TX packages that play the six waveforms one after another. Each segment in the test set is one
  waveform's part of one capture.
* **Interference:** capture `1340` holds hopping smart-meter transmissions on top of the test waveforms. The receiver
  has spurs at DC and +6.6 MHz in every capture.

### 4.2 Waveforms and test set

{{table:hcro_captures}}

* **Synthetic set:** 10,000 random 1024-sample crops per class from the transmitted waveform files at 30.72 MS/s.
  Crops below 10% of the median crop power are rejected. The SSM file is stored at 1 MS/s and is resampled to
  30.72 MS/s.
* **Test set:** 6,000 windows per class, 36,021 windows and 72,042 observations in all.
* **Left out:** the `0937` OFDM capture, because the channel library was extracted from it, and the `1340` Zigbee
  segment, where smart-meter hops are 20-35 dB above the Zigbee signal.
* **Noise-class variant:** OFDM is replaced by a noise class. The noise windows are signal-free stretches of the
  captures: 8 captures supply training noise and 4 held-out captures supply 12,000 test observations. The CMAT model
  does not pass noise through the channel.
* **Not classes:** the hopped-SSM and smart-meter recordings have no synthetic counterpart and are not in the test set.

### 4.3 Channel library

308 estimates from one capture, `6.3.s5.0937.OFDM2min`: the sounding frame looped for about 2 minutes while the
receiver drove toward the S5 transmitter and around it. The capture's SNR is about 13 dB.

* **Flat channel:** 46 ns median RMS delay spread.
* **Full phase coverage:** the receiver moved, so the estimates span the whole circle of carrier phases and a range of
  gains.
* **Raw estimates:** reference symbol only, no delay-domain denoising, not unit power (section 2.3). 308 of 390
  processed frames gave an estimate.

### 4.4 What is unique and what is hard

* **Real transmitters in an occupied band.** The 915 MHz ISM band carries smart-meter hopping that no training set
  models.
* **Captures sit at fixed SNR.** Each fixed-site capture has a nearly constant SNR, so an SNR bin is mostly a group of captures,
  not a noise level. A trend along the SNR axis can be a difference between captures.
* **Classes differ 200-fold in bandwidth inside one window.** SSM (86 kHz), LoRa (160 kHz) and NB-IoT (200 kHz) fill
  under 1% of the 30.72 MHz window. 5G NR (20 MHz) and OFDM (18 MHz) fill most of it.
* **Two wideband classes look alike.** A fully loaded 5G NR carrier and the OFDM class differ mainly at the band
  edge.
* **One library capture.** All 308 channels come from one two-minute drive at one site.
* **Capture defects.** Capture `1245` has a known amplitude-scaling error, and the gate captures are very weak.

### 4.5 Results

{{table:hcro_results}}

The HCRO notebooks report real accuracy at SNR >= 5 dB, the bottom of that family's training AWGN range. The table
gives both thresholds.

Recall per waveform at SNR >= 0 dB:

{{table:hcro_recall_per_class}}

By capture condition at SNR >= 0 dB:

{{table:hcro_by_condition}}

### 4.6 Findings

* **The gap only shows when the channel is in the test.** All three models score 96-100% on clean and AWGN-only
  synthetic validation. Through the measured channels the two baselines fall to 65.4% and 69.7%, close to their real
  accuracy of 59.0% and 68.4%. CMAT + AWGN holds 98.2% through the channels and reaches 92.4% on the real captures.
* **Three classes carry the gain.** SSM goes from 37% to 92%, Zigbee from 43% to 100% and 5G NR from 51% to 94%.
  NB-IoT and OFDM are already above 86% and gain 2-5 points. LoRa drops from 90% to 86%.
* **What the baseline confuses.** Baseline + AWGN calls 47% of 5G NR windows OFDM, 40% of SSM windows LoRa and 21%
  NB-IoT, and 36% of Zigbee windows OFDM and 21% NB-IoT.
* **Interference still costs.** In capture `1340`, CMAT + AWGN scores 51% on 5G NR and 65% on NB-IoT, against
  98-100% on the other seven 5G NR segments.
* **Noise-class variant.** CMAT + AWGN scores 94.5% on signal windows, against 74.7% for Baseline + AWGN. All three
  models call 99.6-100% of the noise windows noise.
* **Baseline 5G NR accuracy falls as SNR rises.** This is not a binning error. Each 5G NR capture sits at one SNR, so
  the bins hold different captures, and within a capture the stronger windows hold a fuller frame, which the baselines
  call OFDM. Baseline + AWGN gets 98% of the 7 dB segment and 13% of a 15 dB segment. CMAT + AWGN is not affected.

## 5. InH

Source: `experiments/inh_cmat` (README, scripts, `compare_inh.ipynb`). Data notes:
`/mnt/hdd/waveform_datasets/InH_cleaned/README.txt`. Library notes: `/mnt/hdd/CMAT_channels/InH/README.md`.

### 5.1 Campaign

* **Radios:** a USRP transmitting at 30.72 MS/s on 915 MHz, and a USRP N320 receiving at 122.88 MS/s with RX gain
  30 dB. All captures were taken on 2026-10-09.
* **Runs:** 13 geometries, tagged 1-10, 10-1, 12 and 13. They cover 2.2 m, 3.9 m and 9.1 m, line of sight and
  non-line of sight, reflectors, full blockage, and one moving run (13).
* **Two packages per run**, captured separately a few minutes apart:
  * **Package A:** 1,060 tastes of all 32 classes, cut from one shared master payload stream. These are the arrays
    the synthetic training set is built from.
  * **Package B:** 124 tastes of 25 classes with independent payloads. It has FH-CW but none of the other seven
    radar and CW classes.
* **Sounding header:** every capture starts with 533 frames of the OFDM sounding frame.
* **Cleaning:** the receiver stream is decimated to 30.72 MS/s, clock offset and carrier frequency offset are
  removed, slow phase drift is tracked out, and each taste is resampled back to its native rate and length. Transmit
  amplitude scaling is removed and the channel gain is kept.

### 5.2 Test sets and channel library

* **Package A:** 6 windows per file, 82,668 windows, 165,336 observations.
* **Package B:** 24 windows per file, 38,664 windows, 77,328 observations.
* **SINR:** 10th to 90th percentile 0.8-29.7 dB on A and 4.2-30.8 dB on B. Each taste was sent at the header's burst
  RMS, so a taste's SNR at its native rate is roughly the header SNR plus 10 log10(30.72 MHz / fs).
* **Library:** 3,453 estimates, one from every 4th header frame of the 26 captures, at 14-41 dB estimate SNR.
  * Runs 1, 4, 5, 6, 7 and 9 are nearly flat over 18 MHz: |H| standard deviation under 2 dB.
  * Runs 2, 8, 10, 10-1 and 12 have 4-15 dB of slope or notches.
  * The A and B captures of a run can differ noticeably, most of all in runs 10 and 10-1.

### 5.3 What is unique and what is hard

* **Carrier phase.** The cleaned captures have frequency offset and slow drift removed, but each window keeps the
  channel's constant phase. A model trained on unrotated synthetic windows never saw a rotated constellation.
* **Payload memorisation.** Package A carries the training payloads, so it tests the channel and hardware gap only.
  Package B is the test of unseen payloads.
* **Native sample rates.** One 18 MHz channel measurement has to be applied to windows whose bandwidth runs from
  96 kHz to 40 MHz. This is what the physical mapping was built for.
* **Held-out geometries.** The lab allows training on the channels of half the runs and testing on the other half.
* **Low header SNR on blocked runs.** Runs 3, 7 and 8 have header SNR between -3.4 and 0.6 dB. Their narrowband
  tastes are still well above the noise because of the bandwidth ratio.

### 5.4 Results

{{table:inh_results}}

* "Held-out runs" scores each window with a model that did not see its run's channels. Two models were trained, each
  with the channels of half the runs.
* Synthetic validation with augmentation is a random draw, so its values move by a few tenths of a point between
  evaluations.

Per run, all windows:

{{table:inh_per_run}}

### 5.5 Findings

* **The gap is large and it is mostly carrier phase.** Baseline + AWGN drops from 94.8% on synthetic validation to
  60.5% on package A, the payloads it trained on. Random phase alone lifts that to 88.2%, and to 79.5% on package B.
  The classes that collapse without it are the phase-sensitive ones: BPSK, PAM4, Zigbee, DSB-AM and Pulsed-CW score
  21-35% at SINR >= 0 dB.
* **Measured channels add on top where the channel is selective.** CMAT + AWGN gains 2.8 points over random phase on
  A and 3.8 on B. The gain sits in the wideband OFDM-type classes and in the selective runs: run 10-1 goes from 70.8%
  to 84.2%, run 2 from 86.0% to 92.6% and run 10 from 89.4% to 95.9%. The flat line-of-sight runs 1 and 9 gain nothing.
* **Held-out runs are mixed.** Scored on runs whose channels were held out, CMAT reaches 88.7% on A, 0.5 points above
  random phase, and 82.0% on B, 2.5 points above. Run 10-1, the most notched channel, keeps only part of its gain when
  held out: 72.9% against 84.2%.
* **The original FFT mapping performs like the physical one here:** 90.9% against 91.0% on A, and 81.8% against 83.3%
  on B. These indoor channels are mild.
* **Package A overstates the linear modulations.** From A to B, CMAT + AWGN recall at SINR >= 0 dB falls from 95% to
  29% for QAM16, from 98% to 49% for 8PSK, from 97% to 54% for QAM64 and from 99% to 77% for QPSK. All package A
  modulation tastes are cut from one master payload stream, so the models appear to recognise those symbol sequences.
  Classes whose identity sits in fixed structure hold up: WiFi, Zigbee, LTE, NB-IoT, BPSK, PAM4, CPFSK, GFSK and AM.
* **AWGN in training matters at low SINR.** Without it, package A accuracy is 18% instead of 40% at -5 to 0 dB. Above
  15 dB the two baselines are within 5 points.

## 6. POWDER

POWDER is an outdoor wireless testbed (<https://powderwireless.net>). Four campaigns were captured there. All use
30.72 MS/s and B210 transmitters.

| campaign | carrier | what was sent | links | sounding | experiment folder |
|---|---|---|---|---|---|
| 2026-10-09 | 3375 MHz | OFDM sounding frame only | Moran and USTAR to the other three sites | this is the sounding | `experiments/powder_cmat` |
| 2026-10-16 | 3375 MHz | lean A | Moran to Guesthouse and USTAR; USTAR to Moran and EBC | none | `experiments/powder_ota_cmat` |
| 2026-10-23 | 3383 MHz | package A and lean A | Moran to USTAR roof; EBC to and from Guesthouse | 3 captures per link | `experiments/powder1023_cmat` |
| 2026-11-07 | 3383 MHz | package A at 4 to 8 TX gain settings | the same three links | 3 captures per link at TX gain 80 dB | `experiments/powder1107_cmat` |

The USTAR endpoint is two different nodes. The 10-09 and 10-16 campaigns use a B210 node at USTAR. The 10-23 and 11-07
campaigns use a rooftop X310 at USTAR. No 10-23 or 11-07 link is in the 10-09 library.

Channel statistics per link:

{{table:channel_libraries @@ rows=^POWDER @@ cols=library;link or run;estimates;captures;estimate SNR, dB;RMS delay spread, ns;std of |H|, dB}}

Figure: `figures/powder/powder_channels_per_link`.

### 6.1 What is unique and what is hard

* **Long outdoor links with real multipath.** The 10-09 links have 267-856 ns of delay spread and notches 10-20 dB
  deep. The USTAR to EBC response is a comb of regularly spaced notches.
* **Low and uneven SNR.** Wideband SNR in the 10-09 sounding runs from -19 to 8 dB. On 10-16, 47% of Moran windows
  and 90% of USTAR windows are below -10 dB.
* **Transmitter distortion.** One of the two 10-09 sounding files arrives distorted by the overdriven transmitter:
  the high-peak reference symbol is about 6 dB low. Estimating over all 13 known symbols averages this out.
* **A transmitter that mostly did not transmit.** Only 3 of the 18 USTAR sounding captures on 10-09 hold signal. On
  10-16, 2,164 of the 2,290 USTAR arrays are slots placed by schedule inference, and they read about -20 dB, which is
  noise.
* **No same-day channels on 10-16.** The lean packages have no sounding header.
* **Few distinct channels on 10-23 and 11-07.** Each link has 3 captures. The frames of a capture are nearly identical
  and share one carrier phase, so each library is 9 distinct channels and 8 to 9 phases.
* **Uncalibrated power.** TX gain is a device setting, not radiated power.

### 6.2 2026-10-09: sounding only, emulated test

Only the sounding frame was transmitted, so there is no real multi-class test for this campaign.

* **Training channels:** the 36 estimates with at least 10 dB SNR from the two undistorted sessions, on Moran to USTAR
  and USTAR to EBC.
* **Emulated test set:** fresh six-class synthetic windows through 90 held-out estimates by linear convolution, then
  AWGN at -10 to 25 dB. The same windows with AWGN only are kept alongside. 38,400 observations.
* **Real test set:** 400 windows from each of 17 signal-bearing OFDM captures not used for training channels, one
  class, 13,600 observations. 25% are at SNR >= 0 dB.
* **Models:** the six-class family. The CMAT + AWGN model uses the physical mapping. Baseline is the HCRO model, which
  was trained on the same synthetic set.

{{table:powder1009_results @@ rows=^(Baseline|Baseline \+ AWGN|CMAT \+ AWGN|CMAT \+ AWGN, original FFT mapping|CMAT \+ AWGN, HCRO channels)$ @@ cols=model;synthetic val, clean;emulated, AWGN only, 0 to 25 dB;emulated, held-out channels, 0 to 25 dB;real OFDM recall, SNR ≥ 0 dB;real OFDM recall, SNR ≥ 5 dB;real HCRO, SNR ≥ 5 dB}}

* **The selective channels open a gap by themselves.** At equal SNR, Baseline + AWGN drops from 97.8% on AWGN-only
  windows to 61.4% through held-out measured channels.
* **CMAT with 36 estimates recovers part of it,** 61.4% to 75.8%, and pays for it on clean signals: 71.9% on AWGN-only
  windows. The library holds two links, both strongly selective, so the model never trains on a near-flat channel.
* **The HCRO library does better on POWDER channels than the POWDER library does:** 85.2%, and it keeps 95.7% on
  AWGN-only windows. It has 308 estimates. With this data, library size and diversity limit the result more than site
  match does.
* **Cross-site check:** POWDER channels raise real HCRO accuracy at SNR >= 5 dB from 69.7% to 72.0% with the physical
  mapping and to 79.8% with the original mapping. HCRO's own channels reach 93.3%.
* **The physical-mapping model is worse on the real OFDM captures** than the original-mapping model: 65.0% against
  84.0% at SNR >= 0 dB. The real test captures come from the distorted session, which may explain part of that.

### 6.3 2026-10-16: 32 classes at very low SNR

* **Data:** lean A, the modulation, protocol and radar subsets of package A, with RX gain 40. Moran transmitted
  3,943 arrays to Guesthouse and USTAR. USTAR transmitted 2,290 arrays to Moran and EBC, of which 126 are supported by
  a timing reference.
* **Test windows:** up to 8 per array. Moran 31,544 windows with median SINR -9.5 dB. USTAR 18,320 windows with median
  -19.9 dB.
* **Channels:** the 10-09 library of 126 estimates, 108 of them on Moran-transmitted links.
* **Models:** the 32-class family. Baselines and the random-phase model are the InH ones, used without retraining.

{{table:powder1016_results}}

* **The data sets the ceiling.** All-window accuracy is 26.2% on Moran and 10.5% on USTAR for CMAT + AWGN, because
  most windows hold no usable signal. Every model scores 6-8% on USTAR's schedule-inferred slots.
* **At SINR >= 0 dB, CMAT + AWGN scores 92-93% on both transmitters.** Baseline + AWGN scores 57%.
* **Measured channels matter most on the USTAR links.** Random phase reaches 91.6% on Moran but 74.8% on USTAR, and
  InH-channel CMAT 79.4%. On USTAR to EBC, the notch-comb channel, CMAT + AWGN scores 96%, random phase 85%, InH-channel
  CMAT 57% and Baseline + AWGN 41%, on 412 observations.
* **Library size beat matching the transmitter.** The Moran-link library of 108 estimates scores 93.5% on Moran and
  91.2% on USTAR. The USTAR-link library of 18 estimates scores 80.9% and 79.2%.
* **Training AWGN down to -10 dB helps below 0 dB without cost above it.** On Moran windows at -10 to -5 dB it scores
  30% against 14%, and at -5 to 0 dB 71% against 61%.
* **Above 0 dB USTAR has 5 classes** with at least 30 observations, against 24 for Moran. Compare the two transmitters
  on shared classes only.

### 6.4 2026-10-23: high SNR, same-day channels

* **Data:** package A on Moran to USTAR roof (1,192 arrays), lean A on EBC to Guesthouse (1,399 arrays) and Guesthouse
  to EBC (1,342 arrays).
* **Test windows:** 9,536, 11,192 and 10,736, with median SINR 13.4, 11.1 and 8.6 dB.
* **Channels:** 135 estimates at 23-29 dB estimate SNR, 45 per link. 54-74 ns delay spread and 1.0-1.4 dB of |H|
  standard deviation.

{{table:powder1023_results}}

* **Higher SNR lifts every model that handles phase.** CMAT + AWGN scores 93.5-94.6% on all windows and 96.8-98.2%
  above 10 dB.
* **On these flat links measured channels add nothing beyond phase.** Random phase, CMAT with the 10-23 library, the
  same library with added random phases, and the 10-09 plus 10-23 library are within about 1 point of each other on
  every link.
* **Mismatched selective channels hurt.** CMAT with the 10-09 library scores 80-84%, 10-14 points below random phase.
* **Phase coverage matters more than link match.** The X310-link library is 3 captures at 119, 110 and -52 degrees.
  The model trained on it scores 61.7% on clean synthetic windows and 70-76% on every real link, its own included,
  because real windows arrive at a uniformly random phase. The B210-link library has 6 capture phases and scores 91.5%
  on the X310 link it never saw.
* **Remaining errors** are radar classes on short windows and WiFi-11ax called 5G NR or LTE. They concentrate below
  10 dB.

### 6.5 2026-11-07: transmit-gain sweep

* **Data:** package A on the same three links at TX gain settings 5 dB apart: 40-75 dB on Moran to USTAR roof, 55-75
  dB on EBC to Guesthouse and 60-75 dB on Guesthouse to EBC. 19,688 arrays from 183 recordings.
* **Test windows:** 75,696, 43,952 and 37,856. The median SINR per gain runs from -15.9 to 16.0 dB on the X310 link
  and from -13.2 to 6.2 dB on the B210 links.
* **Channels:** 135 estimates from sounding at TX gain 80 dB. The links are as flat as on 10-23.
* **Why a sweep:** every gain carries the same tastes, so accuracy against gain changes only the signal level.

{{table:powder1107_by_tx_gain @@ cols=link;TX gain, dB;median SINR, dB;observations;Baseline;Baseline + AWGN;Random phase + AWGN;CMAT + AWGN}}

* **CMAT + AWGN beats Baseline + AWGN at every gain on every link.** At the top gain it scores 95% against 66%, 89%
  against 61% and 87% against 58%.
* **From 0 dB SINR up, CMAT + AWGN is at 90-100% on all three links.** Baseline + AWGN stays at 60-77%.
* **The 11-07 channels add nothing over random phase,** which is within 2 points of CMAT + AWGN at every gain.
* **Below about -5 dB every model falls back to one label.** At the lowest gain the AWGN-trained models put 49-72% of
  all windows on Pulsed-CW, and Baseline puts 72-84% on WiFi-11ax. High accuracy of those classes at low gain is not
  recognition.

Training AWGN of 5 to 30 dB against 0 to 30 dB, with the same channels:

{{table:powder1107_training_awgn_range}}

The two ranges match from 5 dB SINR up. Below that the 5 to 30 dB model is 20 points lower at -5 to 0 dB. The 0 to 30 dB
model is the one used as CMAT + AWGN everywhere.

### 6.6 All days combined

This section pools the three campaigns of the 32-class family: 10-16, 10-23 and 11-07. The 10-09 campaign has a
different class set and one waveform on the air, so it is shown beside the others and not pooled with them.

* **What is pooled:** the eight test sets, 238,832 windows and 477,664 observations. 215,240 observations are at
  SINR >= 0 dB.
* **Models:** Baseline and Baseline + AWGN are one model each for all days. CMAT + AWGN is each campaign's own model,
  so a pooled CMAT number comes from three models: the 10-09 library scores the 10-16 windows, and the 10-23 and 11-07
  libraries score their own days.
* **Weights:** the 11-07 sweep supplies 66% of all observations and 67% of those at SINR >= 0 dB, because the package
  repeats at every gain. The 10-16 campaign supplies 21% of all observations and 4% of those at SINR >= 0 dB.

{{table:powder_all_days_results @@ cols=test sets;observations, SNR ≥ 0 dB;Baseline, SNR ≥ 0 dB;Baseline + AWGN, SNR ≥ 0 dB;CMAT + AWGN, SNR ≥ 0 dB;observations, all;CMAT + AWGN, all}}

Pooled accuracy by SINR bin:

{{table:powder_all_days_accuracy_by_sinr}}

* **Over all days, CMAT + AWGN scores 94.7% at SINR >= 0 dB.** Baseline + AWGN scores 65.1% and Baseline 57.4%.
* **The days agree.** CMAT + AWGN scores 92.4%, 94.4% and 95.0% on the three days, and 92.3-95.4% on the eight test
  sets. Baseline + AWGN scores 57.4%, 66.6% and 64.9% on the three days.
* **Against SINR:** pooled, CMAT + AWGN reaches 90.0% at 0 to 5 dB, 95.1% at 5 to 10 dB and 99.2% at 20 to 25 dB.
  Baseline + AWGN levels off at 65-69% from 5 dB up. Below 0 dB every model drops: CMAT + AWGN scores 66.0% at -5 to
  0 dB and 17.1% at -10 to -5 dB.
* **10-23 is the lower day between 0 and 10 dB:** 83.0% and 91.7% in the two bins, against 90.7-90.8% and 96.6-97.0%
  on the other days. Part of this is class mix. Radar and protocol classes make up 97% of the 10-23 observations at
  0 to 5 dB, against 57-59% on the other days, and the modulation classes that CMAT + AWGN handles best are 3% of
  them. The radar classes are also lower on 10-23 in that bin: 84% against 91-94%.
* **Per waveform:** pooled at SINR >= 0 dB, CMAT + AWGN is at 95% recall or more on 22 of the 32 waveforms and at 90%
  or more on 24. The lowest are WiFi-11ax at 70.8%, LFM-Repeated at 78.3%, WiFi-11n at 83.0%, Phase-Coded-Binary at
  86.4%, Polyphase-Coded at 87.1% and 5G NR at 87.6%.
* **Largest gains:** nine waveforms gain 50 points or more over Baseline + AWGN: Zigbee, PAM4, BPSK, DSB-AM,
  Phase-Coded-Binary, QPSK, Pulsed-CW, QAM16 and WiFi-11b.
* **All windows:** CMAT + AWGN scores 55.8% over all 477,664 observations, because 55% of them are below 0 dB.

Figures: `figures/powder/all_days/`. The pooled recall per waveform is in `tables/powder_all_days_recall_per_waveform`.

## 7. Results across environments

### 7.1 Summary

{{table:accuracy_summary}}

Figure: `figures/cross_environment/accuracy_by_test_set`.

### 7.2 Findings

1. **The synthetic-to-real gap is the same size everywhere.** On the twelve real multi-class test sets, Baseline + AWGN
   scores 57-75% at SNR >= 0 dB.
2. **CMAT + AWGN closes most of it.** It scores 92-95% on the eleven sets that carry training payloads, and 84.6% on
   InH package B. The gain over Baseline + AWGN is 20-36 points.
3. **AWGN alone is not the fix.** Adding AWGN to the baseline gains 1-17 points.
4. **A large part of the CMAT gain is carrier phase.** On flat channels a random phase alone comes within 3 points of
   CMAT: InH package A, POWDER 10-23 and POWDER 11-07.
5. **Measured channels matter where the channel is selective.** They add 13 points on InH run 10-1 and 18 points on
   the POWDER 10-16 USTAR set over random phase.
6. **The wrong channels cost accuracy.** A selective library applied to flat links loses 10-14 points against random
   phase (10-09 library on 10-23 links).
7. **A library needs coverage more than it needs to match the link.** A 108-estimate library from other links beat an
   18-estimate matching one, and a library with about 2 carrier phases failed where one with 6 worked.
8. **Training payloads inflate some classes.** QAM16, 8PSK, QAM64 and QPSK lose 22-66 points on unseen payloads.
9. **Below about -5 dB all models default to one class.** Any class-level accuracy there has to be read against the
   model's fallback label. Sections 8.5 and 8.7 show where that label comes from and what a noise class does to it.

### 7.3 Per waveform

Recall per waveform at SINR >= 0 dB is in section 14.4 and in
`figures/cross_environment/recall_by_waveform_and_environment`.

* **Largest CMAT gains:** PAM4, Zigbee, BPSK, Phase-Coded-Binary, Pulsed-CW, WiFi-11b, QPSK, QAM16 and DSB-AM. Each
  gains 50 points or more on InH package A and on POWDER 10-23.
* **No gain needed:** SSB-AM, CW, FHFM and Costas are at 95% or more with Baseline + AWGN on those sets.
* **Weakest classes with CMAT + AWGN:** WiFi-11ax at 65-83%, LFM-Repeated at 74-96%, and the linear modulations on
  package B.

## 8. Noise-class models

Source: `experiments/noise_class` (README, scripts, `results/`). Figures: `figures/with_noise_class/`. Tables: the
files in `tables/` whose names start with `nz_`.

The 32-class models have to name a waveform for every observation, also when nothing was transmitted in it. This
section adds a 33rd class, noise, to the 32-class family, as the HCRO noise-class variant did for the six-class
family (section 4.2).

The noise-class models were trained twice.

* **First runs, 2026-11-27.** Every observation carried its window's waveform. These runs showed that some
  observations of the signal windows hold no transmitted sample: 1.8% in the test sets and 1.9% in the training set.
* **The models reported here, 2026-11-28.** Each observation is labelled by itself: one in which the transmitter is
  silent throughout is noise. Every figure and table of this section is from these models.

Section 8.5 compares the two sets of runs.

### 8.1 What was retrained

Six models, each a copy of a 32-class model with one more class. Hyperparameters, training AWGN range (0-30 dB),
channel libraries and the physical channel mapping are unchanged.

| name in this packet | run | mirrors | used for |
|---|---|---|---|
| Baseline | `nz_inh_noaug` | `inh_noaug` | InH and every POWDER campaign |
| Baseline + AWGN | `nz_inh_baseline` | `inh_baseline` | InH and every POWDER campaign |
| CMAT + AWGN | `nz_inh_cmat` | `inh_cmat` | InH |
| CMAT + AWGN | `nz_ota_cmat` | `ota_cmat` | POWDER 10-16, with the 10-09 library |
| CMAT + AWGN | `nz_p1023_cmat` | `p1023_cmat` | POWDER 10-23 |
| CMAT + AWGN | `nz_p1107_cmat` | `p1107_cmat` | POWDER 11-07 |

* **All six train on the same 33-class set.** Only the augmentation differs, as for the 32-class models.
* **Labels are per observation.** A 1024-sample window gives two observations of 544 samples (section 2.1). An
  observation whose synthetic samples are all zero is labelled noise, whatever the window's waveform. This relabels
  4,944 of the 256,000 observations of the waveform windows: 19.7% of Pulsed-CW, 11.6% of Phase-Coded-Binary, 11.5%
  of Polyphase-Coded, 10.8% of LFM-Repeated, 3.4% of Costas and under 2% of 13 other classes
  (`experiments/noise_class/results/train_silent_observations.csv`).
* **What a relabelled observation holds.** A window is augmented and normalised as a whole before an observation is
  cut from it. With AWGN in training, a silent observation therefore holds noise at 3 to 30 dB below the window's
  power. In the Baseline, which adds no noise, it holds zeros.
* **Class sizes.** Noise has 12,936 observations: 7,992 from the 3,996 noise windows and the 4,944 silent ones. A
  waveform class has 8,000 less its silent ones, down to 6,423 for Pulsed-CW.
* **Noise windows never go through a channel.** Receiver noise is added after the channel, so CMAT skips the channel
  step for the windows of the noise class. AWGN is still added to them in the AWGN-trained models. A waveform window
  goes through its channel as a whole, silent observations included.
* **The split is unchanged.** Training, validation and calibration hold the same observations as in the first
  runs, so the data of the two sets of runs differs only in the labels of the silent observations.
* **The first runs are kept** in `experiments/noise_class/v1_window_labels/`, with their checkpoints, logs and
  predictions.
* **Not retrained:** the random-phase model and the other ablation models (held-out runs, link libraries, AWGN
  ranges, original FFT mapping). The six-class POWDER 10-09 models have no noise-class version.

### 8.2 Where the noise observations come from

No capture in these campaigns was recorded with the transmitter off, so the noise is taken from the captures
themselves, where the transmitter is silent. Every cleaned array is aligned sample for sample with its source taste,
and the tastes keep their padding and pulse gaps as exact zeros. Noise observations are of two kinds.

**Noise windows** fill the noise class in training and give each test set a block of noise.

* **Rule.** A 1024-sample window is a noise window when the aligned source is zero over the whole window and over a
  guard on both sides. The guard is 10 microseconds or 64 samples, whichever is longer, and it must lie inside the
  array.
* **How much there is.** 8,146 of the 45,243 cleaned arrays hold at least one such window. They belong to 19 classes:
  the bursty protocols and the pulsed radar waveforms. The modulation and analog classes have no silent stretches.
* **Power gate.** The cleaning pipeline restores each taste's source amplitude, so the noise power of an array
  scales with its taste's active RMS. With that removed, the silent windows of one capture at one sample rate agree
  within a few tenths of a dB. A window more than 1.5 dB above its group's median is dropped. This removes 383 of
  53,184 candidate windows, 336 of them in the InH captures.
* **Train and test captures are disjoint.** In each test set the captures that hold silent windows are put in name
  order. Every third one gives training noise and the others give test noise.

**Transmitter-silent observations of signal windows** are in the 32-class test sets already, under a waveform label.

* **Why they exist.** The two observations of a window start at samples 0 and 480. The signal test sets accepted a
  window when it held at least half of its taste's duty cycle. In a low-duty taste one of the two observations can
  lie entirely in a pulse gap.
* **Rule.** An observation is transmitter-silent when the aligned source is zero at every one of its 544 samples
  (`experiments/noise_class/active_fraction.py`). No guard is applied.
* **How many.** 12,638 of the 720,328 observations of the signal windows, or 1.8%. In windows at SINR >= 0 dB it is
  4,768 of 441,346, or 1.1%.
* **Which classes.** In windows at SINR >= 0 dB they are 19.2% of the Pulsed-CW observations, 10.5% of
  Phase-Coded-Binary, 9.5% of Polyphase-Coded, 9.0% of LFM-Repeated, 2.5% of Costas and 1.2% of Bluetooth.
* **They hold only noise.** A window's noise power follows from its power and its SINR. In the 1,864 silent
  observations of windows at SINR >= 10 dB the received power is within 0.6 dB of it, with a median difference of
  0.0 dB. The 208 of them that lie within 16 samples of a transmitted sample are within 0.5 dB.
* **Many lie close to a pulse.** The median distance to the nearest transmitted sample is 136 samples, and 48% of the
  silent observations lie closer to one than the guard of a noise window allows. The power check above is the reason
  no guard is used here.
* **Pulse edges stay signal.** In 1,923 more observations the transmitter is on for under 5% of the samples. They
  keep their waveform label.

{{table:nz_noise_windows}}

* **Training noise class:** 1,996 measured windows, about 500 from each of the four campaigns, 2,000 synthetic
  complex white Gaussian windows, and the 4,944 silent observations of the synthetic waveform windows (section 8.1).
* **Test noise:** each test set gets as many noise windows as its average waveform class has, 11,595 windows and
  23,190 observations in all. With the 12,638 transmitter-silent observations the ten sets hold 35,828 noise
  observations.
* **Signal observations** are the observations of the 32-class test sets in which the transmitter is on: 707,690 in
  all and 436,578 at SINR >= 0 dB. They are in the same order as in the 32-class evaluation, so the two model
  families can be compared on identical observations.
* **SINR is measured over the whole window.** A noise observation has none. Where a table says "window SINR", a
  silent observation is counted under the SINR of the pulse in the other half of its window.

### 8.3 Results

Waveform accuracy is the accuracy over the signal observations, with noise as one more wrong answer a model can
give. The noise observations are scored separately, as the share called noise.

{{table:nz_accuracy_summary @@ cols=test set;signal observations, SNR ≥ 0 dB;Baseline, waveform accuracy;Baseline + AWGN, waveform accuracy;CMAT + AWGN, waveform accuracy;noise observations;Baseline, noise called noise;Baseline + AWGN, noise called noise;CMAT + AWGN, noise called noise;CMAT + AWGN, signal called noise}}

* **Waveform accuracy with CMAT + AWGN** is 92.3-96.6% at SINR >= 0 dB on the nine sets that carry training
  payloads and 84.5% on InH package B. Pooled, it is 91.8% on InH and 95.7% on POWDER.
* **The baselines** score 50.7-69.7% with AWGN and 35.0-61.5% without. Pooled, Baseline + AWGN is at 62.5% on InH and
  67.2% on POWDER.
* **Noise observations called noise:** 76.3-100.0% with CMAT + AWGN. Over all ten sets it is 94.8% for Baseline,
  92.5% for Baseline + AWGN and 90.6% for CMAT + AWGN.
* **Signal observations at SINR >= 0 dB called noise:** 0.2-1.4% with CMAT + AWGN, 0.2-7.0% with Baseline + AWGN and
  3.0-39.7% with Baseline.
* **HCRO for comparison:** the six-class noise variant of section 4 scores 94.5% with CMAT + AWGN, calls 99.6% of its
  noise windows noise and calls 0.8% of its signal windows noise.

The two kinds of noise observation, each by itself:

{{table:nz_noise_recall_by_source @@ cols=test set;noise-window observations;Baseline, noise windows;Baseline + AWGN, noise windows;CMAT + AWGN, noise windows;transmitter-silent observations;Baseline, transmitter silent;Baseline + AWGN, transmitter silent;CMAT + AWGN, transmitter silent}}

* **Both kinds are recognised.** Over the ten sets the three models call 93.4%, 91.2% and 89.2% of the noise-window
  observations noise, and 97.2%, 94.8% and 93.3% of the transmitter-silent ones.
* **The gap between the two kinds is their sample rates.** The noise windows hold more of the hard cases of section
  8.6: 30% of their observations are at 30.72 MS/s, against 18% of the silent ones, and 762 of the 789 noise
  observations at 40 MS/s come from noise windows. At equal sample rate CMAT + AWGN recognises the two kinds alike:
  95.0% and 96.2% up to 20 MS/s, and 79.8% and 81.6% at 30.72 MS/s.
* **Lowest:** the X310 roof receiver on 11-07, where CMAT + AWGN recognises 71.5% of the noise-window observations
  and 84.7% of the silent ones.

Figures: `nz_accuracy_by_test_set`, `nz_noise_detection_by_test_set`. The models and their validation accuracy are in
section 14.6, and recall per class in section 14.7.

### 8.4 What the noise class changes on the signal observations

Each row compares a 32-class model and its 33-class copy on the same observations: the ones in which the
transmitter is on. The 32-class values are therefore slightly above those of sections 5 to 7, which also count the
silent observations under their window's waveform. For CMAT + AWGN it is 91.9% against 91.2% on InH and 95.5%
against 94.7% on POWDER.

{{table:nz_vs_32_classes}}

* **CMAT + AWGN** moves by -0.2 to +1.2 points on nine sets and by -1.6 points on the USTAR set. Pooled, InH goes from
  91.9% to 91.8% and POWDER from 95.5% to 95.7%.
* **Baseline + AWGN** gains 0.7-3.3 points on nine sets and loses 6.8 points on the USTAR set. The two runs did not
  train equally long: the 32-class run stopped early at epoch 79 and the 33-class run went to epoch 120. The gain
  cannot be assigned to the noise class.
* **Baseline** moves by -1.4 to +0.2 points on nine sets and loses 5.2 points on the USTAR set, where it calls 40% of
  the signal observations noise.
* **The USTAR set is small:** 1,347 signal observations in 5 classes at SINR >= 0 dB. OFDM-Generic has 864 of them,
  and its recall with CMAT + AWGN goes from 93.2% to 91.3%.
* **Per waveform, CMAT + AWGN, ten sets pooled:** the largest changes are QAM64 at -3.5 points, WiFi-11g at +2.9,
  QAM16 at +2.1, LFM-Repeated at -2.1 and QPSK at +2.0. Every other waveform moves by 1.5 points or less.
* **No waveform loses to the noise class.** Pulsed-CW recall is 98.2% with 32 classes and 97.4% with 33, and 0.6% of
  its observations are called noise. The waveform most often called noise is WiFi-11ax, at 4.4% of its observations,
  then LFM-Repeated at 2.3%, WiFi-11n at 1.2% and WiFi-11g at 1.0%. Every other waveform is at 0.6% or less.

Figure: `nz_effect_of_noise_class`.

### 8.5 What labelling per observation changed

The first runs and the retrained models are compared here. The first runs are scored twice: with every observation
under its window's waveform, as they were trained, and with the silent observations counted as noise.

{{table:nz_observation_labels_effect}}

* **The scoring moves the numbers.** Under window labels a model that calls a silent observation noise is counted
  wrong. Scoring the first runs per observation raises CMAT + AWGN from 90.6% to 91.5% on InH and from 95.0% to
  96.1% on POWDER. The three 10-23 links gain most, 1.6 to 2.4 points.
* **Retraining barely moves the waveform accuracy.** On the same labels the retrained CMAT + AWGN models are at
  91.8% on InH and 95.7% on POWDER, +0.3 and -0.4 points from the first runs. Per test set the change is -0.8 to
  +2.4 points. Over the ten sets Baseline + AWGN moves by -0.3 points and Baseline by -0.9.
* **The first runs already called the silent observations noise:** 94.0% with CMAT + AWGN, against 93.3% after
  retraining. Their training split held 5,570 observations of noise windows, labelled noise, and 3,435 silent
  observations labelled with one of 18 waveforms, at most 1,090 of them with the same waveform.
* **Two runs of one recipe differ by as much.** The two sets of runs do not share a random seed, so each difference
  in the table is the relabelling plus the run-to-run variation. On package B the first CMAT + AWGN run called 49% of
  the QPSK observations 8PSK and scored 29.8% on QPSK. The retrained run scores 84.3% there, and the 32-class run
  76.8%.
* **Noise windows called noise** go from 91.5% to 89.2% with CMAT + AWGN and rise by 1.0 point with each baseline.
  The CMAT + AWGN loss is on the X310 link of 11-07 and on InH (section 8.6).
* **Weak signals are called noise slightly sooner.** The SINR at which half of the signal observations are called
  noise is 0.2 to 1.7 dB higher than in the first runs, for all three models on InH and on POWDER. With CMAT + AWGN
  on POWDER, 69% of the signal observations at -10 to -5 dB are called noise, against 57% in the first runs.
* **The synthetic validation accuracy rises by 0.5 to 2.3 points.** In the first runs 1.9% of the validation
  observations carried a waveform label that the observation could not show. For Baseline + AWGN the validation
  accuracy goes from 95.3% to 97.2%, and its validation recall of Pulsed-CW from 80.6% to 99.7%.

What the 32-class models call the transmitter-silent observations:

{{table:nz_transmitter_silent_observations @@ cols=test set;observations of signal windows;transmitter silent;share silent;share silent, window SINR ≥ 0 dB;Baseline + AWGN, 32 classes: silent called Pulsed-CW;CMAT + AWGN, 32 classes: silent called Pulsed-CW;CMAT + AWGN, 33 classes: silent called noise}}

* **The 32-class models have no label for them.** The two AWGN-trained models call 84% and 81% of them Pulsed-CW,
  and Baseline calls 91% of them WiFi-11ax. These are the labels the same models give to noise windows (section
  8.7).
* **Pulsed-CW recall of the 32-class models is partly this fallback.** A silent observation of a Pulsed-CW window is
  called Pulsed-CW 86% of the time and counted correct.

{{table:nz_low_duty_classes}}

* **With window labels the noise class seemed to cost Pulsed-CW 17 points:** 96.0% with 32 classes against 78.7%
  with 33. With observation labels it is 98.2% against 97.4%.
* **The other low-duty classes gain about 10 points in both families** when the silent observations are taken out
  of the signal. Phase-Coded-Binary goes from 87% to 97%, Polyphase-Coded from 87% to 96-97% and LFM-Repeated from
  77-79% to 85-87%. Their silent observations were wrong under either model: Pulsed-CW with 32 classes, noise with
  33.
* **This applies to sections 5 to 7 as well.** The 32-class test sets hold the same observations under window
  labels. On the silent ones at SINR >= 0 dB the 32-class CMAT + AWGN models are counted correct 24% of the time,
  nearly all of it on Pulsed-CW windows. Without them the pooled 32-class CMAT + AWGN accuracy goes from 92.9% to
  93.7%.
* **The 32-class training set holds them too,** under waveform labels: 4,944 silent observations, 1,577 of them
  labelled Pulsed-CW. With AWGN in training they hold only noise, which makes them the likely source of the
  Pulsed-CW fallback of the AWGN-trained 32-class models. It was not tested by training a 32-class model without
  them.
* **Pulse edges are still signal.** 811 signal observations at SINR >= 0 dB have the transmitter on for under 5% of
  their samples. CMAT + AWGN names the right waveform for 31% of them and calls 38% noise. With the transmitter on
  for more than half of the observation it calls 0.2% noise.

Figure: `nz_transmitter_silent_observations`.

### 8.6 Where noise is missed

Recall of the noise class by sample rate is in `tables/nz_noise_recall_by_sample_rate`.

* **By receiver, CMAT + AWGN:** 99.9% on the B210 of 10-16, 97.7% on the B210 links of 10-23 and 11-07, 89.1% on
  the N320 of InH and 77.5% on the X310 roof receiver, 87.2% on 10-23 and 76.3% on 11-07.
* **By sample rate, all ten sets:** up to 20 MS/s the three models recognise 99.0%, 97.3% and 95.5% of the noise
  observations. At 30.72 MS/s it is 89.8%, 83.9% and 80.3%, and at 40 MS/s it is 18.5%, 48.2% and 64.9%.
* **40 MS/s windows.** They are wider than the 30.72 MS/s capture, so their noise fills 77% of the band and has
  edges. The models take it for a wideband OFDM signal: on InH, CMAT + AWGN calls 56% of these noise windows
  OFDM-Generic. Recall at 40 MS/s is 99% on 10-16, 92% on the 11-07 B210 links, 44% on InH and 37% on the 11-07
  X310 link.
* **X310 at full band.** At 30.72 MS/s CMAT + AWGN recognises 39% of the X310 noise windows, Baseline + AWGN 65% and
  Baseline 70%. On 11-07 the CMAT + AWGN misses go to OFDM-Generic (31%), WiFi-11g (17%) and WiFi-11ax (10%). At
  20 MS/s and below the same receiver's noise is recognised 94% of the time.
* **That number is not stable between runs.** The first 11-07 CMAT + AWGN run recognised 57% of the full-band noise
  windows of the 11-07 X310 link, and the retrained run recognises 34%. The other retrained models, run on the same
  windows, range from 26% for the InH CMAT model to 96% for the 10-09 one. The 10-09 model pays for it on the
  signal: it calls 4.0% of that link's signal observations at SINR >= 0 dB noise, against 0.2% for the 11-07 model.
* **It is the receiver, not the transmitter.** On the 11-07 X310 link the CMAT + AWGN recall at 30.72 MS/s is 28-37%
  at every TX gain from 40 to 75 dB.
* **DC tone on InH.** CMAT + AWGN calls 21% of the InH noise windows at 1.92 MS/s DSB-AM, 16% at 3.84 MS/s and 8% at
  7.68 MS/s. The two baselines recognise 97-100% of the noise windows at these rates. In a 3.84 MS/s window the tone
  at DC stands 10 dB above the noise density.
* **Few training examples of these kinds.** Of the 1,996 measured training windows, 79 are at 40 MS/s and 93 are
  X310 windows at 30.72 MS/s.

Figure: `nz_noise_spectra`.

### 8.7 Low SNR: noise replaces the fallback label

{{table:nz_signal_called_noise_by_snr}}

* **Where the models give up.** The SINR at which half of the signal observations are called noise is -8.2 dB on
  InH and -5.8 dB on POWDER with CMAT + AWGN, -7.2 dB and -5.4 dB with Baseline + AWGN, and -0.6 dB and -0.9 dB with
  Baseline. On HCRO it is -8.4 dB of wideband SNR with CMAT + AWGN.
* **Below -15 dB on POWDER** the three models call 94%, 95% and 94% of the 72,687 signal observations noise. The
  32-class models named a waveform for the same observations: Baseline said WiFi-11ax for 74%, Baseline + AWGN said
  Pulsed-CW for 77%, and CMAT + AWGN said Pulsed-CW for 49% and FHFM for 36%.
* **The 11-07 sweep shows the same against TX gain.** On the X310 link CMAT + AWGN calls 77% of the signal
  observations noise at 40 dB gain, where the median SINR is -15.9 dB, 12% at 55 dB, 2.7% at 60 dB and 0.4% or less
  from 65 dB up (`tables/nz_powder1107_by_tx_gain`).

What the 32-class models name a noise observation:

{{table:nz_32_class_models_on_noise}}

* **Each 32-class model has one fallback label.** Baseline names 81-96% of the noise observations WiFi-11ax. The
  AWGN-trained models name 71-91% Pulsed-CW. The exception is the 10-16 CMAT model, which names 51% FHFM and 47%
  Pulsed-CW.
* **All-observation accuracy is lower with the noise class and is not comparable.** Over all POWDER signal
  observations CMAT + AWGN scores 54.5% with 33 classes and 56.5% with 32. Below -5 dB the fallback label of a
  32-class model is right for the Pulsed-CW observations, and noise is right for no signal observation.

Figures: `nz_signal_called_noise_vs_snr`, `nz_what_32_class_models_call_noise`.

### 8.8 POWDER, all days, with the noise class

The pooling is that of section 6.6: the eight test sets of 10-16, 10-23 and 11-07, each observation scored by its
own campaign's CMAT model.

{{table:nz_powder_all_days_results @@ cols=test sets;observations, SNR ≥ 0 dB;Baseline, SNR ≥ 0 dB;Baseline + AWGN, SNR ≥ 0 dB;CMAT + AWGN, SNR ≥ 0 dB;noise observations;Baseline, noise called noise;Baseline + AWGN, noise called noise;CMAT + AWGN, noise called noise}}

Pooled waveform accuracy by SINR bin:

{{table:nz_powder_all_days_accuracy_by_sinr}}

* **Over all days, CMAT + AWGN scores 95.7% at SINR >= 0 dB.** Baseline + AWGN scores 67.2% and Baseline 57.4%. The
  32-class values on the same observations are 95.5%, 65.6% and 58.0%.
* **The days agree:** 93.4%, 96.3% and 95.6% with CMAT + AWGN.
* **Against SINR:** CMAT + AWGN reaches 91.6% at 0 to 5 dB, 96.2% at 5 to 10 dB and 99.3% at 20 to 25 dB. Below 0 dB
  it scores 65.8% at -5 to 0 dB and 12.4% at -10 to -5 dB.
* **Noise:** the three models call 94.2%, 92.4% and 91.3% of the 24,540 noise observations noise. By day,
  CMAT + AWGN recognises 99.9%, 95.6% and 87.3%. The 11-07 value is pulled down by the X310 link.
* **Per waveform:** CMAT + AWGN is at 95% recall or more on 23 of the 32 waveforms and at 90% or more on 28. The
  lowest are WiFi-11ax at 71.6%, LFM-Repeated at 85.1%, WiFi-11n at 85.4% and 5G-NR-DL at 87.1%.

Figures: `figures/with_noise_class/powder/all_days/`. The recall per class is in
`tables/nz_powder_all_days_recall_per_waveform`.

### 8.9 Findings

1. **The noise class costs no waveform accuracy.** On the observations with the transmitter on, CMAT + AWGN scores
   93.7% with 33 classes and 93.7% with 32 at SINR >= 0 dB, over the ten test sets: 91.8% against 91.9% on InH and
   95.7% against 95.5% on POWDER.
2. **The CMAT gain is unchanged.** CMAT + AWGN is 29 points above Baseline + AWGN on InH and 28 points above it on
   POWDER. Noise windows never pass through a channel in training, so the gain stays in the waveform classes.
3. **All three models learn the noise class.** They recognise 91-95% of the 35,828 noise observations: 89-93% of
   those from noise windows and 93-97% of the transmitter-silent ones.
4. **The noise class replaces a fallback label.** A 32-class model names most noise observations with one waveform:
   WiFi-11ax without AWGN in training, Pulsed-CW with it. The 33-class models call them noise.
5. **Labelling per observation changed the scores more than the models.** Counting the silent observations as noise
   raises CMAT + AWGN by 1.0 point over the ten sets. Retraining with those labels moves it by less than 0.1 point.
   The first runs already called 94% of the silent observations noise.
6. **Pulsed-CW recall of the 32-class models was partly the fallback.** In 19% of the Pulsed-CW observations the
   transmitter is silent, and the 32-class models were counted correct on most of them. With the transmitter on,
   Pulsed-CW recall is 98% with 32 classes and 97% with 33.
7. **CMAT + AWGN holds on to weak signals longest.** Half of the signal observations are called noise at -8.2 dB on
   InH and -5.8 dB on POWDER, against -0.6 dB and -0.9 dB for the baseline trained without AWGN.
8. **Noise is missed where its spectrum is not flat.** With CMAT + AWGN, recall is 95.5% up to 20 MS/s, 80.3% at
   30.72 MS/s and 64.9% at 40 MS/s, where the window is wider than the capture. At 30.72 MS/s the X310 roof
   receiver's noise windows are recognised 39% of the time, against 59% in the first runs.
9. **Run-to-run variation is as large as most differences in this section.** QPSK recall on InH package B is 76.8%
   with the 32-class run, 29.8% with the first 33-class run and 84.3% with the retrained one. Neither 33-class run
   calls a QPSK observation noise.

## 9. Figure index and suggested captions

Each entry names the file without its extension. Width is the design width in inches; the saved files are cropped
tight. Use `\includegraphics[width=\textwidth]` in a `figure*` for the 7.16 in figures and `width=\columnwidth` for the
3.5 in ones.

### 9.1 Cross-environment, `figures/cross_environment/`

| file | width | suggested caption |
|---|---|---|
| `accuracy_by_test_set` | 7.16 | Accuracy at SNR >= 0 dB on every test set for the three training recipes. Each row is one test set. |
| `snr_by_test_set` | 7.16 | Window SNR of each test set. Line: 5th to 95th percentile. Bar: 25th to 75th percentile. White tick: median. HCRO and the 10-09 real OFDM set use a wideband SNR, the emulated set the applied AWGN level, and the other sets the SINR from a 9-tap fit to the aligned source. |
| `channel_libraries` | 7.16 | Measured channel libraries. Top: example responses over the sounded 18 MHz, five random estimates for HCRO, one per lab run for InH and one per link for POWDER. Bottom: RMS delay spread and standard deviation of the magnitude response across the band, over all estimates of a library, drawn as in the SNR figure. |
| `per_waveform_accuracy_vs_sinr` | 7.16, full page | Accuracy against SINR per waveform. Thick lines: mean over the seven 32-class test sets of InH, POWDER 10-16 and POWDER 10-23 that hold at least 20 observations of the waveform in the bin. Thin lines with squares: the HCRO six-class models, for the four waveforms both families share. |
| `recall_by_waveform_and_environment` | 7.16 | Recall per waveform at SINR >= 0 dB, in percent. Grey cells have fewer than 50 observations. POWDER columns pool the links or transmitters of a campaign. |

The per-waveform mean leaves out the 11-07 sweep, because every taste repeats at each gain.

### 9.2 HCRO, `figures/hcro/`

| file | width | suggested caption |
|---|---|---|
| `hcro_accuracy_vs_snr` | 7.16 | HCRO accuracy against wideband window SNR. Left: the six classes. Right: the variant with a noise class in place of OFDM, signal windows only. |
| `hcro_confusion` | 7.16 | HCRO confusion matrices at SNR >= 0 dB, row-normalised, in percent. Cells under 1% are blank. |
| `hcro_noise_variant_confusion` | 7.16 | As the previous figure for the noise-class variant. Signal windows at SNR >= 0 dB and all noise windows. |
| `hcro_recall_per_class` | 3.5 | HCRO recall per waveform at SNR >= 0 dB. |
| `hcro_synthetic_vs_real` | 3.5 | HCRO accuracy on synthetic validation windows, clean, with AWGN and through the measured channels with AWGN, against accuracy on the real captures. |
| `hcro_accuracy_per_capture` | 7.16, full page | HCRO accuracy per cut segment at SNR >= 0 dB, for the 55 segments with at least 50 observations. Each label gives the waveform, the capture, the segment start, the capture condition and the segment's median SNR. |

### 9.3 InH, `figures/inh/`

| file | width | suggested caption |
|---|---|---|
| `inh_accuracy_vs_sinr` | 7.16 | InH accuracy against window SINR on package A, which carries the training payloads, and package B, which carries independent payloads. |
| `inh_ablation_accuracy_vs_sinr` | 7.16 | InH ablation: random phase alone against measured channels, and CMAT scored on runs whose channels were held out of training. |
| `inh_accuracy_per_run` | 7.16 | InH accuracy per lab run, all windows. |
| `inh_confusion` | 7.16 | InH confusion matrices at SINR >= 0 dB, packages A and B pooled, row-normalised. White lines separate the protocol, digital-modulation, analog and radar classes. |
| `inh_confusion_baseline`, `inh_confusion_baseline_awgn`, `inh_confusion_cmat_awgn` | 5.6 each | The same matrices one model at a time, with class names and cell values in percent. Cells under 1% are blank. |
| `inh_recall_package_a_vs_b` | 3.5 | CMAT + AWGN recall per waveform at SINR >= 0 dB on package A and on package B, sorted by the drop. |
| `inh_synthetic_vs_real` | 3.5 | InH accuracy on synthetic validation windows against accuracy on the real packages, all windows. |
| `inh_channels_per_run` | 7.16 | Measured channel magnitude per lab run. Lines: median over the sounding frames of the package A and package B captures. Bands: 10th to 90th percentile. |

### 9.4 POWDER, `figures/powder/`

| file | width | suggested caption |
|---|---|---|
| `powder_channels_per_link` | 7.16 | POWDER channel magnitude per link. Top: the five links of the 2026-10-09 sounding. Bottom: the three links sounded on 2026-10-23 and again on 2026-11-07. |
| `powder1009_emulated_accuracy_vs_snr` | 7.16 | POWDER 10-09, six classes. Left: synthetic windows through held-out measured channels, then AWGN. Right: the same windows with AWGN only. The fourth model is CMAT trained with the HCRO library. |
| `powder1016_accuracy_vs_sinr` | 7.16 | POWDER 10-16 accuracy against window SINR for the Moran-transmitted and USTAR-transmitted sets. Few windows exceed 10 dB. |
| `powder1016_channel_source` | 7.16 | POWDER 10-16 accuracy at SINR >= 0 dB by the channels used in training. |
| `powder1016_training_awgn_range` | 7.16 | POWDER 10-16: CMAT trained with AWGN from 0 to 30 dB and from -10 to 30 dB. |
| `powder1023_accuracy_vs_sinr` | 7.16 | POWDER 10-23 accuracy against window SINR per link. |
| `powder1023_channel_source` | 7.16 | POWDER 10-23 accuracy on all windows by the channels used in training. |
| `powder1023_phase_coverage` | 3.5 | Carrier phase of 300 test windows per link, against the phases of that link's three sounding captures. |
| `powder1107_sinr_vs_tx_gain` | 3.5 | POWDER 11-07 window SINR against the TX gain setting. Line: median. Band: 10th to 90th percentile. |
| `powder1107_accuracy_vs_tx_gain` | 7.16 | POWDER 11-07 accuracy against the TX gain setting per link. The second tick line is the median window SINR at that gain. |
| `powder1107_accuracy_vs_sinr` | 7.16 | POWDER 11-07 accuracy against window SINR per link, all gains pooled. |
| `powder1107_accuracy_per_waveform_and_tx_gain` | 7.16 | POWDER 11-07, Moran to USTAR roof: accuracy per waveform and TX gain setting, in percent. |
| `powder_confusion` | 7.16 | POWDER confusion matrices at SINR >= 0 dB, pooled over the 10-16, 10-23 and 11-07 test sets, row-normalised. |
| `powder_confusion_baseline`, `powder_confusion_baseline_awgn`, `powder_confusion_cmat_awgn` | 5.6 each | The same matrices one model at a time, with class names and cell values in percent. |
| `powder1016_example_windows_low_sinr`, `_medium_sinr`, `_high_sinr` | PNG | Example received windows of POWDER 10-16 at SINR -10 to -5 dB, -5 to 0 dB and above 0 dB. Coloured: spectrum of the received window. Grey: the part of it explained by the transmitted waveform. |
| `powder1023_example_windows_low_sinr`, `_medium_sinr`, `_high_sinr` | PNG | The same for POWDER 10-23 at SINR below 10 dB, 10 to 15 dB and above 15 dB. |

Notes on four of these:

* **Pooled POWDER matrices:** each window is scored by its own campaign's CMAT model. The 11-07 sweep supplies 145k of
  the 215k observations, and a taste counts once for each gain that reaches 0 dB.
* **Per-waveform heatmap for 11-07:** the high Pulsed-CW values at the lowest gains are the fallback label, not
  recognition. DSB-AM under CMAT + AWGN is mostly real, because its windows sit about 15 dB above the gain's median SINR.
* **Example windows:** panel titles give the class assigned by that campaign's CMAT + AWGN model and its confidence.
  The grey line is a visual aid from the 9-tap fit. The classifier never sees it.
* **Channel-source bars:** blue bars are models trained without measured channels, aqua bars use a library from
  another site or campaign, and orange bars use the campaign's own library or a part of it.

### 9.5 POWDER, all days combined, `figures/powder/all_days/`

| file | width | suggested caption |
|---|---|---|
| `powder_all_days_accuracy_vs_sinr` | 7.16 | POWDER accuracy against window SINR. Left: the 10-16, 10-23 and 11-07 test sets pooled. Right: Baseline + AWGN and CMAT + AWGN on each day. Each window is scored by its own campaign's CMAT model. |
| `powder_all_days_accuracy_by_test_set` | 7.16 | POWDER accuracy at SNR >= 0 dB for every test set, for each day pooled and for all days pooled. The two 10-09 sets use the six-class models and are not part of the pooled rows. |
| `powder_all_days_confusion` | 7.16 | POWDER confusion matrices at SINR >= 0 dB, all days pooled, row-normalised. White lines separate the protocol, digital-modulation, analog and radar classes. |
| `powder_all_days_confusion_baseline`, `powder_all_days_confusion_baseline_awgn`, `powder_all_days_confusion_cmat_awgn` | 5.6 each | The same matrices one model at a time, with class names and cell values in percent. |
| `powder_all_days_recall_per_waveform` | 3.5 | POWDER recall per waveform at SINR >= 0 dB, all days pooled. |
| `powder_all_days_per_waveform_accuracy_vs_sinr` | 7.16, full page | POWDER accuracy against SINR per waveform, all days pooled. Bins with fewer than 20 observations of the waveform are left out. |
| `powder_all_days_observations_per_sinr_bin` | 3.5 | Observations per 5 dB SINR bin by day. Values outside -25 to 30 dB are counted in the end bins. |

* **Same matrices as `powder_confusion`.** The four `powder_all_days_confusion` files hold the same numbers as the
  `powder_confusion` files of section 9.4. They are repeated here so that this folder is a complete set.
* **Pooling weights observations, not days.** The 11-07 sweep supplies two thirds of the observations. The by-day
  panel and the per-day rows show each day by itself.

### 9.6 Noise-class models, `figures/with_noise_class/`

Every file name starts with `nz_`. "Waveform accuracy" is accuracy over signal observations, with noise as one more
possible wrong answer. In the 32-class family a noise observation comes from a noise window or is a transmitter-silent
observation of a signal window (section 8.2).

`cross_environment/`:

| file | width | suggested caption |
|---|---|---|
| `nz_accuracy_by_test_set` | 7.16 | Waveform accuracy at SNR >= 0 dB of the models with a noise class, on every test set. |
| `nz_noise_detection_by_test_set` | 7.16 | Noise detection per test set. Left: share of noise observations called noise. Right: share of signal observations at SNR >= 0 dB called noise. |
| `nz_effect_of_noise_class` | 7.16 | Accuracy at SINR >= 0 dB of the 32-class models (rings) and the 33-class models (dots) on the same signal observations. The number beside a row is the change in points. |
| `nz_signal_called_noise_vs_snr` | 7.16 | Share of signal observations called noise against window SNR, for HCRO, InH and POWDER. |
| `nz_what_32_class_models_call_noise` | 7.16 | What the 32-class models name a noise observation, in percent of the noise observations of each campaign. Rows are the waveforms that receive at least 3% in some column. |
| `nz_transmitter_silent_observations` | 7.16 | Observations of signal windows in which the transmitter is silent throughout, all ten test sets. Left: what the 32-class and the 33-class models call them. Right: CMAT + AWGN recall at SINR >= 0 dB of the six waveforms with at least 1% such observations, when every observation carries its window's label and when the silent ones are labelled noise. The number beside a row is the change in points from 32 to 33 classes. |
| `nz_noise_spectra` | 7.16 | Average spectrum of the noise test windows per receiver, for four native sample rates, each relative to its median. A 40 MS/s window is wider than the 30.72 MS/s capture, so its noise ends at +-15.36 MHz. |

`hcro/`:

| file | width | suggested caption |
|---|---|---|
| `nz_hcro_accuracy_vs_snr` | 3.5 | HCRO with a noise class in place of OFDM: waveform accuracy against wideband window SNR. |
| `nz_hcro_confusion` | 7.16 | HCRO with a noise class: confusion matrices for signal windows at SNR >= 0 dB and all noise windows, row-normalised, in percent. |
| `nz_hcro_recall_per_class` | 3.5 | HCRO with a noise class: recall per class at SNR >= 0 dB. The noise value is over all noise windows. |

`inh/`:

| file | width | suggested caption |
|---|---|---|
| `nz_inh_accuracy_vs_sinr` | 7.16 | InH with a noise class: waveform accuracy against window SINR on package A and package B. |
| `nz_inh_confusion` | 7.16 | InH with a noise class: confusion matrices, packages A and B pooled, for signal observations at SINR >= 0 dB and all noise observations. The last row and column are the noise class. |
| `nz_inh_confusion_baseline`, `nz_inh_confusion_baseline_awgn`, `nz_inh_confusion_cmat_awgn` | 5.6 each | The same matrices one model at a time, with class names and cell values in percent. |
| `nz_inh_accuracy_per_run` | 7.16 | InH with a noise class: waveform accuracy per lab run, all signal observations. |
| `nz_inh_recall_package_a_vs_b` | 3.5 | CMAT + AWGN recall per class at SINR >= 0 dB on package A and on package B, noise class included, sorted by the drop. |
| `nz_inh_synthetic_vs_real` | 3.5 | InH with a noise class: accuracy on the synthetic validation observations against accuracy on the real packages, all observations, noise included. |

`powder/`:

| file | width | suggested caption |
|---|---|---|
| `nz_powder1016_accuracy_vs_sinr` | 7.16 | POWDER 10-16 with a noise class: waveform accuracy against window SINR for the two transmitters. |
| `nz_powder1023_accuracy_vs_sinr` | 7.16 | POWDER 10-23 with a noise class: waveform accuracy against window SINR per link. |
| `nz_powder1107_accuracy_vs_sinr` | 7.16 | POWDER 11-07 with a noise class: waveform accuracy against window SINR per link, all gains pooled. |
| `nz_powder1107_accuracy_vs_tx_gain` | 7.16 | POWDER 11-07 with a noise class: waveform accuracy against the TX gain setting per link. The second tick line is the median window SINR at that gain. |

`powder/all_days/`:

| file | width | suggested caption |
|---|---|---|
| `nz_powder_all_days_accuracy_vs_sinr` | 7.16 | POWDER with a noise class: waveform accuracy against window SINR. Left: the 10-16, 10-23 and 11-07 test sets pooled. Right: Baseline + AWGN and CMAT + AWGN on each day. |
| `nz_powder_all_days_accuracy_by_test_set` | 7.16 | POWDER with a noise class: waveform accuracy at SINR >= 0 dB for every test set, for each day pooled and for all days pooled. |
| `nz_powder_all_days_confusion` | 7.16 | POWDER with a noise class: confusion matrices, all days pooled, for signal observations at SINR >= 0 dB and all noise observations. |
| `nz_powder_all_days_confusion_baseline`, `nz_powder_all_days_confusion_baseline_awgn`, `nz_powder_all_days_confusion_cmat_awgn` | 5.6 each | The same matrices one model at a time, with class names and cell values in percent. |
| `nz_powder_all_days_recall_per_waveform` | 3.5 | POWDER with a noise class: recall per class at SINR >= 0 dB, all days pooled. The noise value is over all noise observations. |
| `nz_powder_all_days_per_waveform_accuracy_vs_sinr` | 7.16, full page | POWDER with a noise class: accuracy against SINR per waveform, all days pooled. |

* **The three HCRO figures repeat existing results.** The HCRO noise-class models are the ones of section 4. Their
  figures are drawn again here so that this folder covers all three environments.
* **Noise spectra need the raw noise windows once.** The figure caches its numbers in
  `figure_data/nz_noise_spectra.csv`.

## 10. Table index

Every table is in `tables/` as `.csv`, `.tex` and `.md`.

| file | contents |
|---|---|
| `test_sets` | what each test set is: payloads, receiver, classes, observations, SNR percentiles, SNR measure, CMAT library |
| `accuracy_summary` | the three models per test set at SNR >= 0 dB and on all observations |
| `accuracy_summary_snr_ge_0` | the compact version, with the CMAT gain in points |
| `accuracy_by_snr` | the three models per test set and 5 dB SNR bin. The CSV also holds the observation counts |
| `recall_by_waveform` | recall of the 32 waveforms at SINR >= 0 dB per test-set group and model |
| `channel_libraries` | estimates, captures, estimate SNR, delay spread and selectivity per library, lab run and link |
| `models` | every model: run name, synthetic set, channels, mapping, AWGN range, best epoch |
| `waveform_classes` | the 32 classes: family, tastes per package, native sample rates, occupied bandwidths |
| `hcro_captures`, `hcro_results`, `hcro_recall_per_class`, `hcro_by_condition` | HCRO test set and results |
| `inh_results`, `inh_per_run`, `inh_recall_per_class` | InH results, per run and per waveform on both packages |
| `powder1009_results`, `powder1016_results`, `powder1023_results` | all models of the three campaigns |
| `powder1107_by_tx_gain`, `powder1107_training_awgn_range` | the sweep per link and gain, and the AWGN-range comparison |
| `powder_all_days_results` | POWDER per test set, per day pooled and all days pooled, at SNR >= 0 dB and on all observations |
| `powder_all_days_accuracy_by_sinr` | POWDER accuracy by SINR bin, all days pooled and per day. The CSV also holds the observation counts |
| `powder_all_days_recall_per_waveform` | POWDER recall of the 32 waveforms at SINR >= 0 dB, all days pooled |
| `nz_noise_windows` | noise class: signal, transmitter-silent and noise-window observations per test set, arrays with silent stretches, captures giving training and test noise |
| `nz_models` | the six noise-class models: channels, AWGN range, best epoch, synthetic validation accuracy |
| `nz_accuracy_summary`, `nz_accuracy_summary_compact` | noise-class models per test set: waveform accuracy at SNR >= 0 dB, noise observations called noise, signal observations called noise |
| `nz_noise_recall_by_source` | share called noise for the noise windows and for the transmitter-silent observations, per test set and pooled |
| `nz_vs_32_classes` | accuracy at SINR >= 0 dB without and with the noise class on the same signal observations, per test set and pooled |
| `nz_transmitter_silent_observations` | transmitter-silent observations of signal windows per test set: how many, and what the 32-class and 33-class models call them |
| `nz_low_duty_classes` | the six waveforms with at least 1% silent observations: CMAT + AWGN recall with window labels and with observation labels |
| `nz_observation_labels_effect` | the first runs (labels per window) against the retrained models (labels per observation): accuracy, noise recall and signal called noise, pooled and per test set |
| `nz_signal_called_noise_by_snr` | share of signal observations called noise per 5 dB SNR bin, from -25 to 25 dB |
| `nz_noise_recall_by_sample_rate` | share of noise observations called noise per campaign and native sample rate |
| `nz_32_class_models_on_noise` | the three waveforms each 32-class model names most often for a noise observation |
| `nz_recall_by_waveform` | noise-class models: recall of the 33 classes at SINR >= 0 dB per test-set group |
| `nz_inh_results`, `nz_powder1107_by_tx_gain` | noise-class models on InH and on the 11-07 sweep |
| `nz_powder_all_days_results`, `nz_powder_all_days_accuracy_by_sinr`, `nz_powder_all_days_recall_per_waveform` | the POWDER all-days tables for the noise-class models |

The `.tex` files hold a `tabular` only. Wrap each in `table` or `table*`, add `\caption` and `\label`, and load
`booktabs`. Wide tables need `\resizebox` or a column selection.

## 11. Caveats that apply to every number

* **Single seeds.** Every model is one training run. Differences of 1-2 points between models are within what a second
  seed could move.
* **Epoch cap.** Most augmented models reached the 120-epoch cap with their best epoch at 109-120, so they were still
  improving.
* **Observations are not independent.** A window gives two overlapping observations, an array gives up to 8 windows,
  and the same taste recurs across runs, links and gains. No confidence intervals are given for that reason.
* **Training payloads.** Every 32-class test set except InH package B carries the payloads the models trained on.
* **SNR measures differ.** A threshold of 0 dB is not the same condition for a wideband SNR and for the SINR fit.
* **Channel-augmented validation is a random draw.** Its values move by a few tenths of a point between evaluations.
* **Few classes at high SINR in some sets.** POWDER 10-16 USTAR has 5 classes above 0 dB. On the 10-23 X310 link the
  modulation and analog classes have no windows below 10 dB.
* **Noise comes from the test captures.** The noise windows are transmitter-silent stretches of the over-the-air
  arrays, taken from captures that gave no training noise. They share receiver, site and day with the training noise
  of their campaign. The transmitter-silent observations are part of the signal windows themselves. The noise results
  therefore test a known receiver's noise, not an unseen receiver.
* **No guard around a pulse.** An observation is noise when the transmitted samples are zero over all of it, even if
  a pulse ends one sample earlier. In windows at SINR >= 10 dB the power of these observations is within 0.6 dB of
  the window's noise estimate (section 8.2). An observation that holds only a pulse edge is scored as signal.
* **Low-SINR signal observations keep their waveform label.** A noise-class model that calls an observation at
  -15 dB noise is counted wrong, although no detectable signal is in it. On the low-SNR sets the all-observation
  accuracy of the noise-class models is lower than that of the 32-class models for this reason, and the two are not
  comparable.
* **The noise-class models are separate training runs.** A difference of 1-2 points from the 32-class model of the
  same recipe, or between the first runs and the retrained ones, is within what a second seed could move. Single
  classes move more: QPSK recall on InH package B differs by 55 points between the two 33-class runs. The
  Baseline + AWGN pair also differs in training length: 79 epochs with 32 classes and 120 with 33.
* **Sections 5 to 7 score window labels.** 1.8% of the observations of the 32-class test sets hold no transmitted
  sample (section 8.2), and so do 1.9% of the synthetic set's waveform observations. The 32-class models were
  trained and scored with them under their window's waveform. Leaving them out moves the pooled 32-class
  CMAT + AWGN accuracy at SINR >= 0 dB from 92.9% to 93.7%. Pulsed-CW recall is the number they change most. Only
  section 8 labels them noise.
* **The ablation models have no noise class.** Random phase + AWGN, the held-out runs, the link libraries, the
  AWGN ranges and the original FFT mapping exist with 32 classes and window labels only.

## 12. Facts the records do not hold

These are not in the dataset notes, READMEs or metadata used for this packet. Fill them in from the campaign logs
before they go into the paper.

* **HCRO:** what the acronym stands for and where the site is, the capture dates, the transmitter radios, transmit
  power and antennas, and the distances for all but one group of segments.
* **InH:** the transmitter USRP model, the antennas, and the run 10-1, 12 and 13 distances.
* **POWDER:** link distances and antenna heights, and whether the B210 nodes of 10-09 and 10-16 are rooftop or
  dense-deployment units. The capture files name them `cnode-<site>-dd-b210`, while earlier READMEs here call them
  rooftop nodes.
* **Lean A:** the number of tastes sent on 2026-10-16.
* **Noise:** no capture was recorded with the transmitter off. The records do not say whether the tone at DC in the
  InH noise windows is transmitter carrier leakage or a receiver offset, or what raises the noise density at the
  lower band edge of the POWDER 10-16 captures.
* **Two folders on the drive are not used here:** `/mnt/hdd/wireless_waveforms/POWDER_cleaned_1114`, which looks like
  a newer POWDER campaign, and `/mnt/hdd/waveform_datasets/HCRO_cleaned`. Neither has been evaluated.

## 13. Regenerating the packet

From `experiments/report_figures/src`, with the `~/venvs/tprime` environment:

```
python make_figures.py        # figures/ and figure_data/, about 2 minutes
python make_tables.py         # tables/
python make_specs.py          # this document, from technical_specs.template.md
```

* `packet_common.py` holds the model names, the plot style and the loaders. It reads the test sets through
  `experiments/cross_env/cross_common.py`.
* `make_figures.py --only hcro` builds one group. `--only all_days` builds the POWDER all-days set and
  `--only noise_class` the noise-class set. `make_tables.py` takes the same two values.
* The noise-class figures and tables read `experiments/noise_class/results`. To rebuild those results, run
  `make_noise_sets.py`, `train.sh`, `active_fraction.py` and `eval_nz.py` there, in that order (README in that
  folder). `finish_pipeline.sh` runs everything after training. The table `nz_observation_labels_effect` also reads
  the predictions of the first runs in `experiments/noise_class/v1_window_labels/results`.
* The tables in this document are filled in from `tables/*.md` by `make_specs.py`. Edit the prose in
  `technical_specs.template.md`, not here.
* The phase-coverage figure needs the raw 10-23 test windows once. It caches its numbers in
  `figure_data/powder1023_phase_coverage.csv`. The noise-spectra figure does the same with the noise windows, in
  `figure_data/nz_noise_spectra.csv`.

## 14. Appendix: full tables

### 14.1 Models

{{table:models}}

Best epoch is the epoch of the saved checkpoint, the one with the lowest validation loss.

### 14.2 The 32 waveform classes

{{table:waveform_classes}}

Counts and ranges are from run 1 of the InH campaign.

### 14.3 Accuracy by SNR bin

{{table:accuracy_by_snr}}

A dash marks a bin with fewer than 200 observations.

### 14.4 Recall per waveform at SINR >= 0 dB

{{table:recall_by_waveform}}

A dash marks fewer than 50 observations.

### 14.5 InH recall per waveform on packages A and B

{{table:inh_recall_per_class}}

### 14.6 Noise-class models

{{table:nz_models}}

The two baselines are validated through all four channel libraries, and each CMAT model through its own. The
validation observations are labelled as in training: a transmitter-silent one is noise.

### 14.7 Noise-class models: recall per class at SINR >= 0 dB

{{table:nz_recall_by_waveform}}

The noise row is over all noise observations. A dash marks fewer than 50 observations.
