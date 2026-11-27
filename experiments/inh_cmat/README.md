# CMAT on the InH indoor over-the-air dataset

This tests channel-measurement-augmented training (CMAT) on the indoor lab campaign. The channels come from the
campaign's OFDM sounding headers. T-PRIME is trained on the clean source library, with and without those measured
channels, and tested on the real cut-out tastes.

Results are in [`compare_inh.ipynb`](compare_inh.ipynb), with figures in `results/figures/` and numbers in
`results/results.json`. A summary is at the end of this file.

## Data

| what | where |
|---|---|
| cleaned OTA tastes, per class, native sample rate, `(copies, N)` | `/mnt/hdd/waveform_datasets/InH_cleaned` (read its `README.txt`) |
| sounding OFDM headers, 30.72 MS/s, `(frames, 38400)` | `/mnt/hdd/waveform_datasets/InH_cleaned/sounding_ofdm` |
| raw 122.88 MS/s N320 captures | `/mnt/hdd/waveform_datasets/inlab_InH` (not used here) |
| source waveform library (`.mat`, `iq` at native rate) | `/mnt/hdd/waveform_datasets/wireless_waveforms` (read only) |
| measured channel library (output of this experiment) | `/mnt/hdd/CMAT_channels/InH` (has its own `README.md`) |

The campaign transmitted from a USRP at 30.72 MS/s to an N320 at 915 MHz, RX gain 30 dB. It covers 13 runs
(2.2-9.1 m, LOS/NLOS, reflectors, blockage, one moving run), each with two separate captures:

* **Package A**: 1,060 tastes of all 32 classes with the shared master payload. These are the same arrays as the
  library's release set.
* **Package B**: 124 tastes of 25 classes (no radar or CW) with independent payloads, from `test_payload/`.

Every package starts with 533 frames of the MathWorks OFDM sounding frame (`InH-ota/reference/OFDM_peak.bin`,
identical to `OFDM_peaknorm.bin` from the HCRO/POWDER work). Each taste was sent at the header's burst RMS, so a
taste's SNR at its native rate is roughly the header SNR plus 10*log10(30.72 MHz / fs).

## Pipeline

| step | script | output |
|---|---|---|
| channel library | `extract_inh_channels.py` | `/mnt/hdd/CMAT_channels/InH/{all,fold_X,fold_Y}/chanEst_*.mat`, `index.csv` |
| random-phase ablation library | (inline, see *Runs*) | `data/INH_FLAT_PHASE/` (360 flat channels) |
| synthetic training set | `make_synth_set.py` | `data/INH_SYNTH/<class>/*.mat` (`waveform`, `fs`, `taste`) |
| real test sets | `make_real_set.py` | `data/INH_REAL/{A,B}.npz` |
| training | `train.sh` | `checkpoints/<run>/`, `logs/<run>.log` |
| evaluation | `eval_inh.py` | `results/results.json`, `results/preds_*.npz`, `results/test_meta.npz` |
| notebook | `build_notebook.py` -> `compare_inh.ipynb` | `results/figures/*.png` |
| all of the above after training | `finish_pipeline.sh` | |

`inh_common.py` holds paths, the class order (the TX order), run scenarios, folds and the window rule. The OFDM
receiver is shared with the POWDER experiment in `experiments/common/ofdm_sounding.py`. Training uses
`~/t-prime-ext` (branch `hcro`) and the `~/venvs/tprime` env. Hyperparameters match the HCRO and POWDER runs:
6 layers, slice 64, sequence 16, lr 2e-4, batch 122, up to 120 epochs, early stopping at patience 15 with
1% min delta. Training AWGN is uniform in 0-30 dB, which covers the bulk of the real SINRs (10th-90th
percentile about 1-30 dB).

### Channel library

The sounding rows are already CFO-corrected and frame-aligned. For every 4th frame of each of the 26 headers,
the extractor does LS over the 13 known symbols, zeroes CIR taps outside [-16, 256) and scales to unit mean power.
That gives 3,453 estimates with 14-41 dB estimate SNR, all above the 10 dB floor.

Header wideband SNR ranges from -4.6 dB (run 8, full blockage) to 26 dB (runs 9 and 13). RMS delay spread is
30-100 ns, which includes about 30 ns of TX/RX filter response. Several runs (1, 4, 5, 6, 7, 9) are nearly flat
over 18 MHz, with |H| standard deviation under 2 dB. Others (2, 8, 10, 10-1, 12) have 4-15 dB of slope or notches.
Run 13 (moving) varies from frame to frame; run 10-1's A and B captures differ substantially.

### Windows at native sample rates

The cleaned tastes are stored at their native rates (96 kHz-40 MHz). T-PRIME is therefore trained and tested on
1024-sample windows at native rate. The synthetic and real windows of a taste have the same rate, and the real
row is aligned with its source.

* **Window rule (both sets):** a window is used only if the aligned source window holds signal (`active_starts`).
  Its active fraction must be at least half the taste's duty cycle. This excludes padding and radar dead time.
* **Synthetic:** 4,000 windows per class, spread evenly across the class's transmitted tastes (taste treated as
  cyclic, as transmitted). 128,000 windows in all.
* **Real A:** 6 windows per file, 82,668 windows. **Real B:** 24 windows per file, 38,664 windows.
* **Per-window SINR:** the real window is least-squares fitted with a 9-tap FIR applied to the aligned source. It
  counts noise, interference, distortion and timing error, and absorbs gain, phase and small delays.

### Applying a measured channel at native rate

CMAT's `apply_channel_via_fft` assumes 30.72 MS/s windows. It places the 15 kHz estimate on 30 kHz bins, which
stretches the response 2x in frequency (see `../powder_cmat/README.md`). At native rates it is further off: a
192 kHz LoRa window would get the full 18 MHz of selectivity.

The opt-in `--chan_mapping physical` in `~/t-prime-ext` was generalised for this experiment.
`apply_channel_physical(h, x, fs)` reads the window rate from the `fs` field of each training `.mat` file. It
interpolates the estimate at each FFT bin's true frequency, m * fs / 1024, and holds the edge values beyond
+-9 MHz. At 30.72 MS/s it is bit-identical to the previous version.

As a result, narrowband windows get an almost flat complex gain, while wideband ones (WiFi, LTE/NR, OFDM, ATSC, fast
radar) get the measured selectivity. Two other t-prime-ext changes were needed: the InH class names were added to
`--protocols`, and the channel loader caches its file list and estimates per worker. Re-listing a 3,453-file
library on every sample was about 30% of the augmentation cost.

## Runs

All runs share the synthetic set, the split and the hyperparameters, and all but `inh_noaug` train with AWGN 0-30 dB.

| run | channel augmentation |
|---|---|
| `inh_baseline` | none |
| `inh_noaug` | none, and no AWGN: clean synthetic windows only (as the HCRO `noaug` run) |
| `inh_phase` | ablation: flat channel with a random phase (`data/INH_FLAT_PHASE/`) |
| `inh_cmat` | all 13 runs' measured channels, physical mapping |
| `inh_cmat_foldX` | channels of runs 1, 3, 5, 7, 9, 10-1, 13 only |
| `inh_cmat_foldY` | channels of runs 2, 4, 6, 8, 10, 12 only |
| `inh_cmat_fft` | all channels, CMAT's original `apply_channel_via_fft` |

`inh_cmat_oof` is not a separate model. Each real window is scored by the fold model that did not see its run's
channels, which measures CMAT on unmeasured environments in the same lab.

## Results (2026-10-20)

| model | val AWGN | val measured channels | real A | real A, SINR >= 10 dB | real B | real B, SINR >= 10 dB |
|---|---|---|---|---|---|---|
| Baseline | 94.8% | 62.7% | 60.5% | 65.3% | 56.8% | 59.6% |
| Baseline, no AWGN | 83.5% | 55.3% | 53.5% | 61.1% | 55.2% | 59.1% |
| Random phase only | 96.1% | 90.7% | 88.2% | 94.5% | 79.5% | 83.2% |
| CMAT | 94.2% | 95.3% | 91.0% | 96.1% | 83.3% | 86.2% |
| CMAT, held-out runs (`inh_cmat_oof`) | - | - | 88.7% | 94.8% | 82.0% | 85.5% |
| CMAT, original FFT mapping | 95.2% | 93.9% | 90.9% | 96.2% | 81.8% | 85.3% |

Package A recall at SINR >= 10 dB for the classes where the models differ most:

| class | Baseline | Random phase only | CMAT | CMAT, held-out runs | CMAT, FFT mapping |
|---|---|---|---|---|---|
| WiFi-802.11g | 46% | 79% | 92% | 91% | 92% |
| WiFi-802.11n-HT-Mixed | 64% | 72% | 95% | 88% | 92% |
| WiFi-802.11ax-HE-SU | 38% | 66% | 82% | 77% | 89% |
| WiFi-802.11b | 43% | 90% | 99% | 99% | 99% |
| OFDM-Generic | 83% | 88% | 100% | 98% | 97% |
| BPSK | 23% | 100% | 100% | 94% | 100% |
| PAM4 | 25% | 100% | 99% | 95% | 99% |
| Zigbee | 22% | 99% | 99% | 99% | 99% |
| DSB-AM | 32% | 99% | 98% | 89% | 98% |

What the runs show:

* **The gap is large.** The baseline drops from 94.8% on synthetic validation to 60.5% on real package A. Those are
  the very payloads it trained on, so this gap is purely channel and hardware.
* **Most of it is carrier phase.** Training with a random phase alone lifts real A to 88.2% (B 79.5%). The
  cleaned captures have CFO and slow phase drift removed, but each window keeps the channel's constant phase. The
  baseline never sees a rotated constellation, so phase-sensitive classes collapse: BPSK, PAM4, Zigbee, DSB-AM
  and Pulsed-CW score 22-33%. Any baseline for this data should include random phase.
* **AWGN in training matters mainly at low SINR.** Without it, package A accuracy drops from 40% to 18% at -5 to
  0 dB, and from 57% to 44% at 0 to 5 dB. Above 15 dB the two baselines are within 5 points, and on package B
  within 2 points above 10 dB. The model trained without noise has never seen noise in a signal's gaps, so it calls
  noise-filled radar dead time WiFi-11ax (Pulsed-CW 79%, Phase-Coded-Binary 38%, LFM-Repeated 33%). The confusion
  matrices and the accuracy over the full SINR range are in notebook section 9 (`results/figures/9a`-`9d`).
* **The measured channels add on top, where the physics says they should.** CMAT gains 2.8 points over
  phase-only on A and 3.8 points on B. The gain sits in the wideband OFDM-type classes: WiFi g/n/ax/b and
  OFDM-Generic gain 9-23 points. It also sits in the frequency-selective runs:
  * run 10-1: 70.8% -> 84.2%
  * run 2: 86.0% -> 92.6%
  * run 10: 89.4% -> 95.9%
  * run 13 (moving): 89.9% -> 94.8%

  The flat LOS runs (1, 9) gain nothing. Narrowband classes see an almost flat slice of the channel at their
  native rate, so for them CMAT is equivalent to random phase.
* **On runs whose channels were held out, the result is mixed.** Out-of-fold CMAT scores 88.7% on A (+0.5 over
  phase-only) and 82.0% on B (+2.5).
  * The fold-X model on its six unseen runs scores 92.2%, the same as CMAT trained on every run (91.8%) and 3.9
    points above phase-only.
  * The fold-Y model on its seven unseen runs scores 85.7%, 2.5 points below phase-only. It is weaker even on flat,
    narrowband classes (DSB-AM 89%), which points to a weaker training outcome rather than a channel mismatch.
  * Run 10-1, the most notched channel, keeps only part of its gain when held out (72.9% vs 84.2%). Its notch
    structure is not covered by the other runs.
* **The original FFT mapping performs like the physical one** (A 90.9% vs 91.0%; B 81.8% vs 83.3%). It applies
  the 18 MHz response to every window whatever its rate. These indoor channels are mild, and the measured benefit
  appears as generic phase and frequency-selectivity robustness rather than an exact channel match.
* **Package A overstates the linear modulations.** QPSK, 8PSK, QAM16 and QAM64 lose 20-65 points from A to B,
  on every B taste, including those whose parameters match an A twin exactly (QAM16: 92% on A, 16-40% per B
  taste). All A modulation tastes are cut from the same master payload stream, so the models appear to recognise
  those symbol sequences. Synthetic validation shares the payloads too. For these classes B is the honest test.

### How much of each waveform changes between packages A and B

`ab_payload_overlap.py` compares each B source array with its release twin (same parameters, independent RNG)
after removing the one random carrier-phase gain. Output: `results/ab_payload_overlap.csv` (per taste) and
`results/ab_payload_overlap_by_class.csv`.

* **Nothing structural survives** in 5G NR, FHFM, OFDM-Generic, the linear and FSK modulations, SSB-AM, WBFM and
  FH-CW. B's generator draws everything random from its own seed, so even fields that could have been fixed differ
  (for example 5G NR shares only 0.4% of its energy).
  Some identical samples there are chance agreements of random symbols, not fixed fields: CPFSK 29% (the phase
  returns to the same state), FH-CW 6% (the same tone in a dwell) and BPSK 2%.
* **The packet protocols keep their preamble or header, and sometimes pilot-only symbols.**
  The fixed lead-ins match the standards: WiFi 11g 19.6 us (L-STF/L-LTF/L-SIG), 11n 35.6 us, 11ax 39.6 us,
  11b 191 us (long preamble + PLCP header), Zigbee 189 us (SHR + PHR), ATSC 75 us (field sync), and
  LoRa (preamble + 4.25) * 2^SF / BW. The fixed share of the packet is:
  * WiFi 10-22% (pilots also keep 4-10% of the energy in the data symbols)
  * 11b 49-60%
  * Zigbee 27%
  * LTE 22%
  * ATSC 20%
  * LoRa 20-60%
  * Bluetooth 10%
* **DSB-AM** has almost no identical samples, but 96% of its energy is the unmodulated carrier, which is the same
  in A and B.
* **NB-IoT:** the downlink tastes change completely. The uplink single-tone tastes match on 56-63% of samples,
  mostly by chance: each symbol is long, and two random pi/2-BPSK bits agree half the time.
* **Effect on accuracy.** CMAT recall on twin pairs only (the same parameters in A and B):
  * Classes whose identity sits in fixed structure or robust statistics hold up: WiFi, Zigbee, LTE, NB-IoT,
    OFDM-Generic, BPSK, PAM4, CPFSK, GFSK and AM.
  * The drops are in fully payload-dependent classes with fine symbol detail: QPSK 99.7 -> 76.7%, 8PSK
    97.9 -> 50.4%, QAM16 91.7 -> 28.5%, QAM64 97.8 -> 54.9%, WBFM 99.6 -> 75.9%, FH-CW 82.7 -> 67.8%,
    FHFM 99.0 -> 86.3%, 5G NR 84.4 -> 69.8% and Bluetooth 96.0 -> 81.6%.

Caveats:

* All runs are single seeds.
* The five augmented runs reached the 120-epoch cap still improving (best epochs 113-120); the baseline
  early-stopped at 79.
* Per-window SINR comes from a fit to the aligned source, so it includes distortion and timing error as well as
  noise.
* Accuracy counts each transformer observation (2 per window), as in the HCRO evaluation.

Suggested next steps:

1. **Include random phase in the baseline**, and compare CMAT against that.
2. **Train on independent payload realizations** (fresh payloads per synthetic window, or the B-style generator),
   so that package A tests the channel rather than payload recall.
3. **Repeat the fold runs with 2-3 seeds and a longer epoch cap**, to settle the held-out-run question.
4. **Add a run with deep notches (like 10-1) to fold Y's library**, or form folds by channel type, to test
   whether held-out notch structure is what limits transfer.
