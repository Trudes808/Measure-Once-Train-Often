# Baseline vs CMAT across all environments

This folder puts every T-PRIME / CMAT experiment side by side: HCRO, POWDER 2026-10-09 / 10-16 / 10-23 / 11-07, and
InH packages A and B. Each test set is scored with three models:

* **Baseline:** synthetic only, no AWGN.
* **Baseline + AWGN:** synthetic plus AWGN.
* **CMAT + AWGN:** synthetic plus the environment's own measured channels, plus AWGN.

Nothing is retrained or re-evaluated here. `cross_common.py` reads each experiment's saved predictions. The one
exception is the POWDER 10-09 sets, which had no no-AWGN model: the HCRO no-AWGN model, trained on the same 6-class
synthetic set, was evaluated on them with `../powder_cmat/eval_powder.py --models hcro:noaug --out
results/_extra_noaug`.

| file | contents |
|---|---|
| `compare_all.ipynb` (from `build_notebook.py`) | summary tables, confusion matrices per environment, accuracy vs SINR per waveform, the 11-07 TX-gain sweep |
| `results/summary_test_sets.csv` | what each test set is: package, receiver, classes, observations, SNR, CMAT library |
| `results/summary_accuracy.csv`, `.md` | the three models per test set, at SNR >= 0 dB and on all observations |
| `results/per_waveform_acc_vs_sinr.csv` | every point of the per-waveform plot, with the number of sets and observations behind it |
| `results/figures/2{a,b,c}_confusion_{hcro,inh,powder}.png` | the three models per environment, SNR >= 0 dB |
| `results/figures/3_per_waveform_acc_vs_sinr.png` | accuracy vs SINR per waveform, averaged over environments and splits |
| `results/figures/4{a,b,c,d}_*.png` | POWDER 11-07 TX-gain sweep: SINR vs gain, accuracy vs gain and vs SINR per link, per-waveform heatmap |
| `results/power_sweep_by_gain.csv` | accuracy of every model per link and TX gain in the 11-07 sweep |

Things to know:

* **SNR measures differ by family.** The 32-class sets (InH and POWDER 10-16 / 10-23 / 11-07) use the 9-tap SINR fit.
  HCRO uses a wideband SNR against the noise floor. POWDER 10-09 uses the applied AWGN level (emulated) and a wideband
  SNR (real OFDM).
* **CMAT model per POWDER window:** each 32-class POWDER window is scored by its own campaign's CMAT model. That is
  the 10-09 channels for the 10-16 sets, the 10-23 channels for the 10-23 sets and the 11-07 channels for the 11-07
  sets. InH uses `inh_cmat` (all 13 runs' channels) and HCRO uses `ssmfix_shiftfix_cmat`.
* **How the per-waveform lines average:** each point is the mean over the 32-class test sets with at least 20
  observations of that waveform in that bin, so every environment and split counts equally. HCRO's 6-class models
  are overlaid only for 5G NR, LoRa, NB-IoT and Zigbee, and are not averaged in.

## Accuracy at SNR >= 0 dB

| environment | campaign | test set | Baseline | Baseline + AWGN | CMAT + AWGN |
|---|---|---|---|---|---|
| HCRO | X410 captures | HCRO captures | 59.0% | 68.4% | 92.4% |
| HCRO | X410 captures | HCRO captures, noise-class variant | 63.4% | 74.7% | 94.5% |
| POWDER | 2026-10-09 | Emulated: synthetic through held-out measured channels | 53.6% | 61.4% | 75.8% |
| POWDER | 2026-10-09 | Real OFDM sounding only (1 class) | 63.8% | 78.4% | 65.0% |
| POWDER | 2026-10-16 | Moran TX | 43.1% | 57.5% | 92.3% |
| POWDER | 2026-10-16 | USTAR TX | 39.9% | 56.9% | 92.9% |
| POWDER | 2026-10-23 | Moran -> USTAR roof | 61.3% | 66.6% | 94.6% |
| POWDER | 2026-10-23 | EBC -> Guesthouse | 58.7% | 66.4% | 94.7% |
| POWDER | 2026-10-23 | Guesthouse -> EBC | 58.7% | 66.8% | 94.0% |
| POWDER | 2026-11-07 | Moran -> USTAR roof, TX gain 40-75 dB | 58.8% | 65.8% | 95.2% |
| POWDER | 2026-11-07 | EBC -> Guesthouse, TX gain 55-75 dB | 54.8% | 63.6% | 94.2% |
| POWDER | 2026-11-07 | Guesthouse -> EBC, TX gain 60-75 dB | 56.6% | 64.3% | 95.4% |
| InH | 2026-10-09 | Package A | 57.0% | 62.8% | 94.5% |
| InH | 2026-10-09 | Package B | 56.4% | 57.7% | 84.6% |

The all-observation numbers are in `results/summary_accuracy.md`.

The 11-07 sweep sets are in the tables and the POWDER confusion matrix, where they make up 145k of the 215k
observations at SNR >= 0 dB. They are not in the per-waveform average, because every taste is repeated at each gain.
Section 4 of the notebook plots them by gain, and the results by gain are in `../powder1107_cmat/README.md`.
