# CMAT on the POWDER testbed

This repeats the HCRO baseline-vs-CMAT T-PRIME experiment with a channel library measured on the
[POWDER](https://powderwireless.net) testbed. The HCRO version lives in `~/t-prime-ext/cmat_hcro`; its final
results are in `results/hcro_final`.

* **Baseline**: T-PRIME transformer trained on synthetic waveforms + AWGN.
* **CMAT**: the same model, split and hyperparameters, plus convolution with a measured POWDER channel before the
  AWGN.

Results are in [`compare_powder.ipynb`](compare_powder.ipynb), with figures in `results/figures/` and numbers in
`results/results.json`. A summary is at the end of this file.

## Data

`/mnt/hdd/waveform_datasets/POWDER_sounding_2026-10-09` (moved there from `/mnt/ssd/Pdata_10.9/data` on 2026-10-21) holds four Shout `save_iq_w_tx` sessions recorded on 2026-10-09. All were at 3375 MHz and
30.72 MS/s, with B210 nodes at TX gain 80 and RX gain 50. Each RX captured 3 repeats of 384,000 samples (12.5 ms).

| session | TX file | TX node | RX nodes |
|---|---|---|---|
| `MoranTX_..._17-35-21` | `OFDM_x50.bin` | moran | ustar, ebc, guesthouse |
| `peaknorm_MoranTX_..._17-39-08` | `OFDM_x50_peak.bin` | moran | ustar, ebc, guesthouse |
| `peaknorm_USTARTX_..._17-43-19` | `OFDM_x50_peak.bin` | ustar | moran, ebc, guesthouse |
| `USTARTX_..._17-46-31` | `OFDM_x50.bin` | ustar | moran, ebc, guesthouse |

Things to know about this data:

* **Only OFDM was transmitted.** The TX loops one 38,400-sample frame of the MATLAB OFDM example. That frame is
  identical to `/mnt/ssd/normalized_waveforms/OFDM_peaknorm.bin`: FFT 2048, CP 512, 1200 subcarriers at 15 kHz;
  symbol 0 is sync, symbol 1 is reference. No other class was captured, so a real multi-class
  synthetic-to-real gap cannot be measured at POWDER (see *Test sets*).
* **The USTAR transmitter mostly did not transmit.** Only 3 of its 18 captures contain signal: normal session
  ->moran rep0, and peaknorm session ->ebc rep2 and ->guesthouse rep2. The other 15 are receiver noise only, which
  is handy for checking the noise-floor estimate.
* **Low SNR.** Wideband SNRs are about -3 to +8 dB in the `OFDM_x50.bin` sessions and -5 to -19 dB in the
  `OFDM_x50_peak.bin` sessions.
* **`OFDM_x50.bin` arrives distorted.** It is received ~12.7 dB stronger than the peak-normalised file, but the
  reference symbol (PAPR 15.7 dB) arrives ~6 dB below the data symbols. LS estimates against the clean frame are
  also inconsistent from symbol to symbol, yet the received frames repeat exactly. This fits deterministic
  TX-side distortion, such as PA or DAC overdrive. A memoryless clipping model did not reproduce it.

## Pipeline

| step | script | output |
|---|---|---|
| channel library | `extract_powder_channels.py` | `data/POWDER_CHANNELS/{all,train,heldout}/chanEst_*.mat`, `index.csv` |
| real OFDM test set | `make_powder_real_set.py` | `data/POWDER_REAL/OFDM.npz` |
| emulated 6-class test set | `make_emulated_set.py` | `data/POWDER_EMULATED/emulated.npz` |
| training | `train.sh` (`PAIRS="hcro lowsnr"`, then `PAIRS=phys`) | `checkpoints/<run>/`, `logs/<run>.log` |
| evaluation | `eval_powder.py` | `results/results.json`, `results/preds_*.npz`, `results/test_meta.npz` |
| notebook | `build_notebook.py` -> `compare_powder.ipynb` | `results/figures/*.png` |
| all of the above after training | `finish_pipeline.sh` | |

`powder_common.py` holds the OFDM sounding receiver: CFO, timing, LS estimation and the noise floor. Training
uses `~/t-prime-ext` (branch `hcro`, with the shift-fixed CMAT and the `~/venvs/tprime` env). The synthetic set
`data/POWDER_SYNTH` links to `~/t-prime-ext/data/HCRO_SYNTH_v2`, because the synthetic crops do not depend on the
site. Hyperparameters match the HCRO final runs: 6 layers, slice 64, sequence 16, lr 2e-4, batch 122, up to 120
epochs, early stopping at patience 15 with 1% min delta.

### Channel estimation (Python port of the MATLAB sounding receiver)

1. Coarse CFO from the CP (lag-2048 autocorrelation), refined with the frame period (lag-38400).
2. Frame timing from cross-correlation with the known TX frame. The strongest path becomes delay 0.
3. **LS over all 13 known symbols of each frame** (reference + 12 data), with each symbol's common phase aligned.
   The MATLAB receiver used for HCRO keeps only the reference symbol. Here that gives -5 to -10 dB estimate SNR,
   because the links are weak and the reference symbol is the one most damaged by the TX distortion. Using all
   known symbols gains ~11 dB and averages out the distortion, which changes from symbol to symbol.
   `--estimator ref` gives the MATLAB-equivalent estimate.
4. **Delay-domain denoising.** CIR taps outside [-16, 256) samples are zeroed; the measured delay spread is under
   ~150 samples (5 us). This gains another ~9 dB.
5. Each estimate is scaled to unit mean power and saved as `chanEstCurrent` (1200 x 1 complex, ascending
   frequency, DC excluded): the format CMAT reads.

Self-checks: on a simulated 3-path channel with CFO the estimator recovers the channel exactly (-149 dB NMSE
without noise), and the estimated SNR tracks the true NMSE. The frame-consistency noise floor matches the
noise-only USTAR captures within 0.1 dB at moran, ebc and guesthouse.

Estimate SNR after denoising: 13.5-19 dB in the `OFDM_x50` sessions; 15 dB on peaknorm moran->ustar and
ustar->ebc; ~5 dB on peaknorm moran->ebc; ~0 dB on moran/ustar->guesthouse.

### Split

* **CMAT training channels** (`train`): the peaknorm sessions, whose TX file is the synthetic OFDM frame, with
  estimate SNR >= 10 dB. That is 36 estimates from 4 captures on links moran->ustar and ustar->ebc.
* **Held-out channels** (`heldout`): the `OFDM_x50` sessions with estimate SNR >= 10 dB, 90 estimates from 10
  captures on moran->ustar (*seen* link, 4 min apart), ustar->moran (*reverse*), moran->ebc and moran->guesthouse
  (*unseen*). They are used only to build the emulated test set.

### Test sets

1. **Emulated POWDER, 6 classes** (`make_emulated_set.py`). Fresh synthetic crops go through the held-out
   channels by physical linear convolution at 30.72 MS/s with the measured CIR, then get AWGN at
   -10, -5, ..., 25 dB. The same crops with AWGN only are stored alongside. This is the multi-class stand-in for
   real POWDER captures. Beyond the measured +-9 MHz the response holds the outermost measured value; see the
   5G NR caveat under *Results*.
2. **Real POWDER OFDM** (`make_powder_real_set.py`). 400 random 1024-sample windows per capture from the 17
   signal-bearing captures not used for training channels. Each window gets a wideband SNR against that capture's
   noise floor, measured from frame-to-frame consistency. 25% of windows are >= 0 dB and 14% are >= 5 dB, all of the
   latter on moran->ustar.
3. **Real HCRO** (`~/t-prime-ext/data/HCRO_REAL_OOD`). The six-class X410 set from the HCRO study, used here as a
   cross-site check.

## CMAT's channel mapping stretches the channel 2x in frequency

`apply_channel_via_fft` (`preprocessing/TPrime_dataset.py`) interpolates the 1024-sample window to 2048 points and
takes a 2048-point FFT, giving bins 30 kHz apart. It then multiplies the centre 1201 bins by the 1200-subcarrier
estimate, which is sampled every **15 kHz**. The measured response is therefore stretched 2x in frequency, and
every channel delay is halved. A pure 20-sample delay comes out as a 10-sample delay. Against a physical
linear-convolution emulation of a measured POWDER channel, the CMAT output reaches only -11 dB NMSE.

`~/t-prime-ext` now has an opt-in `--chan_mapping physical` (`TPrimeDataset.apply_channel_physical`). It samples
the estimate at each FFT bin's true frequency (subcarrier 2m for bin m) and holds the edge values beyond +-9 MHz.
That brings it to -34 dB NMSE against the same emulation. The default stays `cmat`, so existing runs and
published numbers are unchanged. The `cmatphys` runs use the physical mapping; they show whether the mapping
matters, and are not part of the published recipe. The HCRO channels go through the same stretch.

## Runs

| run | AWGN, dB | channels |
|---|---|---|
| `powder_baseline` | 5-30 | none |
| `powder_cmat` | 5-30 | POWDER train, CMAT mapping |
| `powder_cmatphys` | 5-30 | POWDER train, physical mapping |
| `powder_lowsnr_baseline` | -10-30 | none |
| `powder_lowsnr_cmat` | -10-30 | POWDER train, CMAT mapping |
| `powder_lowsnr_cmatphys` | -10-30 | POWDER train, physical mapping |
| `hcro:ssmfix_baseline`, `hcro:ssmfix_shiftfix_cmat` | 5-30 | none / HCRO, CMAT mapping (existing checkpoints) |

## Results (2026-10-15)

Emulated columns give the mean over the 0-25 dB SNR grid. "Real POWDER OFDM" is OFDM recall (one class).

| run | val clean | emulated, AWGN only | emulated, POWDER channels | real POWDER OFDM >= 0 dB | >= 5 dB | real HCRO >= 5 dB |
|---|---|---|---|---|---|---|
| `powder_baseline` | 99.6% | 97.8% | 61.4% | 78.4% | 97.5% | 69.7% |
| `powder_cmat` | 87.1% | 80.6% | 75.0% | 84.0% | 98.9% | 79.8% |
| `powder_cmatphys` | 75.3% | 71.9% | 75.8% | 65.0% | 74.8% | 72.0% |
| `powder_lowsnr_baseline` | 99.3% | 98.9% | 62.7% | 83.1% | 98.1% | 70.1% |
| `powder_lowsnr_cmat` | 82.0% | 80.6% | 74.3% | 81.3% | 97.6% | 78.8% |
| `powder_lowsnr_cmatphys` | 77.2% | 76.6% | 76.5% | 61.0% | 69.8% | 75.1% |
| `hcro:ssmfix_baseline` | 99.6% | 97.6% | 61.2% | 81.5% | 98.2% | 70.4% |
| `hcro:ssmfix_shiftfix_cmat` | 98.1% | 95.7% | 85.2% | 72.9% | 92.2% | 93.3% |

Emulated POWDER channels, per-class recall at SNR 5-25 dB:

| run | 5G NR | LoRa | NB-IoT | OFDM | SSM | Zigbee |
|---|---|---|---|---|---|---|
| `powder_baseline` | 15% | 96% | 95% | 98% | 47% | 23% |
| `powder_cmat` | 26% | 93% | 98% | 100% | 86% | 63% |
| `powder_cmatphys` | 40% | 92% | 98% | 91% | 84% | 63% |
| `hcro:ssmfix_shiftfix_cmat` | 46% | 94% | 99% | 92% | 98% | 99% |

What the runs show:

* **The POWDER channel opens a large gap.** At equal SNR, the baseline drops from 98% on AWGN-only windows to 61%
  through held-out measured POWDER channels. The losses are 5G NR (called OFDM), Zigbee (called OFDM or NB-IoT) and
  SSM (called LoRa or NB-IoT). These are the same classes the baseline fails on the real HCRO captures
  (55%, 37% and 42% recall there).
* **CMAT with POWDER channels recovers about 37% of that gap** (61% to 75%). SSM goes from 47% to 86%
  and Zigbee from 23% to 63%. On real POWDER OFDM over unseen links at SNR >= 0 dB, recall goes from 22% to 41% (674 windows).
  Clean-channel accuracy pays for it: 99.6% falls to 87% on clean validation and to 81% on emulated AWGN-only
  windows. The library holds 36 estimates from only 2 links, all strongly frequency-selective, so the model never
  trains on a near-flat channel.
* **CMAT trained on HCRO channels does better on POWDER channels (85%) than CMAT trained on POWDER channels.**
  It also keeps its clean accuracy (96%). The HCRO library holds 308 estimates and is nearly flat: RMS delay
  spread 0.05 us, against 0.3-0.7 us at POWDER (notebook section 1). With this data, the size and diversity of the
  POWDER library limit the result more than site specificity does.
* **Cross-site:** POWDER channels raise real HCRO accuracy at SNR >= 5 dB from 70% to 80%. HCRO's own channels
  reach 93%.
* **Physical channel mapping:** it gives the best 5G NR recall (40-48%) and a slightly better emulated total (76%).
  However, it loses more clean accuracy (72-77%) and is clearly worse on the real POWDER OFDM captures
  (65% at SNR >= 0 dB). The real OFDM test captures come from the overdriven `OFDM_x50.bin` sessions, which may
  explain part of that. On this data it is not a clear win.
* **Training AWGN range (-10-30 dB vs 5-30 dB):** this makes little difference on the emulated set.
  Low-SNR training helps the baseline on real low-SNR OFDM windows (78% to 83%).
* **Emulation vs air:** on the four held-out links at 5-10 dB, emulated OFDM recall matches real OFDM recall for
  the baseline and CMAT (97% vs 97% and 99% vs 99%). Below 5 dB the emulation is optimistic, probably because of
  the TX distortion in the real captures.

Caveats:

* There is no real multi-class POWDER test. The multi-class numbers come from emulation, and the real test covers
  OFDM only; 25% of its windows are at SNR >= 0 dB.
* 5G NR depends on the channel beyond the measured +-9 MHz (see `make_emulated_set.channel_fir`). Zeroing that
  region drops baseline 5G NR recall to 81% even on a flat channel, so the 5G NR numbers rest on the edge-hold
  extrapolation.
* All runs are single seeds.

Suggested next captures:

1. **The other five classes over the same POWDER links.** This gives a real multi-class test; add the captures
   to `make_powder_real_set.py`.
2. **Peak-normalised TX files** at a TX gain that does not compress, so the waveform arrives undistorted.
3. **More links and times for the channel library.** Also check the USTAR transmitter, which was mostly silent.
4. **A wider sounding waveform.** It would cover the band edges that the 18 MHz OFDM leaves unmeasured.
