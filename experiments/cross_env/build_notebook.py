"""Generate compare_all.ipynb: Baseline vs Baseline + AWGN vs CMAT + AWGN across every environment and test set
(HCRO, POWDER 10-09 / 10-16 / 10-23 / 11-07, InH A / B). Reads the experiments' saved predictions through cross_common.SETS.
"""
import os
import nbformat as nbf

EXP = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook()
nb.metadata['kernelspec'] = {'name': 'tprime', 'display_name': 'Python (tprime venv)', 'language': 'python'}  # ~/venvs/tprime
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Baseline vs CMAT across all environments

Every T-PRIME experiment so far, side by side. Each test set is scored with three models of the same architecture and
hyperparameters:

| model | training data |
|---|---|
| **Baseline** | synthetic waveforms only, no AWGN |
| **Baseline + AWGN** | synthetic waveforms + AWGN |
| **CMAT + AWGN** | synthetic waveforms through the environment's own measured channels + AWGN |

| environment | test sets | classes | models |
|---|---|---|---|
| **HCRO** | X410 captures (main, and the noise-class variant) | 6 | `~/t-prime-ext/cmat_hcro` |
| **POWDER 2026-10-09** | synthetic through held-out measured channels (emulated), and real OFDM sounding | 6 | `powder_cmat` |
| **POWDER 2026-10-16** | lean A from the Moran and USTAR transmitters | 32 | `powder_ota_cmat` (CMAT: 10-09 channels) |
| **POWDER 2026-10-23** | package A on Moran -> USTAR roof, lean A on EBC <-> Guesthouse | 32 | `powder1023_cmat` (CMAT: 10-23 channels) |
| **POWDER 2026-11-07** | package A at a sweep of TX gains on the same three links (section 4) | 32 | `powder1107_cmat` (CMAT: 11-07 channels) |
| **InH** | packages A and B over 13 lab runs | 32 (B: 25) | `inh_cmat` |

* **Model families:** the 32-class sets share one model family (the InH synthetic set). HCRO and POWDER 10-09 use the
  6-class HCRO family. For POWDER 10-09, Baseline is the HCRO no-AWGN model (same synthetic set) and CMAT is the
  physical-mapping run.
* **SNR measures differ by family.** The 32-class sets use the per-window SINR from a 9-tap least-squares fit of the
  aligned source. HCRO uses a wideband SNR against the receiver noise floor. The 10-09 sets use the applied AWGN
  level (emulated) and a wideband SNR (real OFDM).
* **Unit:** accuracy counts transformer observations, two per 1024-sample window.
""")

code("""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

EXP = __EXP__
sys.path.insert(0, EXP)
from cross_common import SETS, ROLES, CLASSES32, HCRO_TO_32
RESULTS_DIR = os.path.join(EXP, 'results')
FIG_DIR = os.path.join(RESULTS_DIR, 'figures'); os.makedirs(FIG_DIR, exist_ok=True)
DATA = [dict(s, **s['load']()) for s in SETS]
for d in DATA:
    d['label'] = f"{d['env']} {d['campaign']}: {d['name']}" if d['env'] != 'HCRO' else f"HCRO: {d['name']}"
SHORT = {'WiFi-802.11n-HT-Mixed': 'WiFi-11n', 'WiFi-802.11ax-HE-SU': 'WiFi-11ax', 'WiFi-802.11g': 'WiFi-11g',
         'WiFi-802.11b': 'WiFi-11b', 'Zigbee-802.15.4-OQPSK': 'Zigbee', 'Phase-Coded-Binary': 'PhaseCoded-Bin',
         'Polyphase-Coded': 'Polyphase', 'Nbiot': 'NB-IoT', 'ssm': 'SSM', '5GNR': '5G NR'}

# --- style: blue = no measured channels (dotted = no AWGN), orange = CMAT, as in the per-experiment notebooks
INK, INK2, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
BLUE, ORANGE = '#2a78d6', '#eb6834'
STYLE = {'Baseline': dict(color=BLUE, ls=':', marker='v', mfc=SURFACE),
         'Baseline + AWGN': dict(color=BLUE, ls='-', marker='o', mfc=BLUE),
         'CMAT + AWGN': dict(color=ORANGE, ls='-', marker='o', mfc=ORANGE)}
SEQ_BLUE = LinearSegmentedColormap.from_list('seq_blue', ['#f4f8fe', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'text.color': INK, 'axes.titlecolor': INK, 'axes.titlesize': 12, 'axes.titleweight': 'semibold',
    'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'font.size': 10, 'legend.frameon': False, 'lines.linewidth': 2, 'figure.dpi': 110,
})
PCT = plt.matplotlib.ticker.PercentFormatter(1.0)

def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name + '.png'), dpi=160, bbox_inches='tight')

def acc(d, role, lo=None):
    y, p, s = d['y'], d['pred'][role], d['snr']
    m = np.ones(len(y), bool) if lo is None else (s >= lo)
    return np.mean(p[m] == y[m]) if m.any() else np.nan
""".replace('__EXP__', repr(EXP)))

md("""
## 1. Summary of all experiments

**What each test set is.** The CMAT column names the channel library the CMAT + AWGN model was trained with, and its
number of estimates.
""")
code("""
idx = pd.MultiIndex.from_tuples([(d['env'], d['campaign'], d['name']) for d in DATA], names=['environment', 'campaign', 'test set'])
inv = pd.DataFrame({'package / payloads': [d['package'] for d in DATA],
                    'receiver': [d['rx'] for d in DATA],
                    'classes': [len(np.unique(d['y'])) for d in DATA],
                    'observations': [len(d['y']) for d in DATA],
                    'median SNR, dB': [np.nanmedian(d['snr']) for d in DATA],
                    'share at SNR >= 0 dB': [np.mean(d['snr'] >= 0) for d in DATA],
                    'SNR measure': [d['snr_measure'] for d in DATA],
                    'CMAT channels': [d['channels'] for d in DATA]}, index=idx)
display(inv.style.format({'observations': '{:,.0f}', 'median SNR, dB': '{:.1f}', 'share at SNR >= 0 dB': '{:.0%}'}))
inv.to_csv(os.path.join(RESULTS_DIR, 'summary_test_sets.csv'))
""")

md("""
**Accuracy, at SNR >= 0 dB and on all observations.** The SNR >= 0 dB table is the comparable one. Most of the
2026-10-16 POWDER windows are below -10 dB, where every model is near chance, so its all-observation numbers mostly
measure noise. In the HCRO noise-class variant, the noise windows have no SNR and count only in the all-observation
table. The 10-09 real OFDM set has one class.
""")
code("""
tab0 = pd.DataFrame({r: [acc(d, r, 0) for d in DATA] for r in ROLES}, index=idx)
taball = pd.DataFrame({r: [acc(d, r) for d in DATA] for r in ROLES}, index=idx)
fmt = lambda t, cap: (t.style.format('{:.1%}', na_rep='-').background_gradient(cmap=SEQ_BLUE, axis=None, vmin=0, vmax=1)
                      .set_caption(cap))
display(fmt(tab0, 'Accuracy at SNR >= 0 dB'))
display(fmt(taball, 'Accuracy on all observations'))
both = pd.concat({'SNR >= 0 dB': tab0, 'all observations': taball}, axis=1)
both.to_csv(os.path.join(RESULTS_DIR, 'summary_accuracy.csv'))
with open(os.path.join(RESULTS_DIR, 'summary_accuracy.md'), 'w') as f:
    f.write('| environment | campaign | test set | ' + ' | '.join(f'{r}, SNR >= 0 dB' for r in ROLES) + ' | '
            + ' | '.join(f'{r}, all' for r in ROLES) + ' |\\n|' + '---|' * (3 + 2 * len(ROLES)) + '\\n')
    for k in idx:
        f.write('| ' + ' | '.join(k) + ' | ' + ' | '.join(f'{v:.1%}' for v in both.loc[k].values) + ' |\\n')
""")

md("""
## 2. Confusion matrices per environment

All three models on windows at SNR >= 0 dB. Each environment pools its test sets:
* **HCRO:** the X410 captures, 6 classes.
* **InH:** packages A and B over all 13 runs.
* **POWDER:** the real 32-class sets, 2026-10-16 (Moran and USTAR TX), 2026-10-23 (all three links) and the
  2026-11-07 TX-gain sweep (all three links, every gain). Each window is scored by its own campaign's CMAT model: the
  10-09 channels for 10-16, the 10-23 channels for 10-23 and the 11-07 channels for 11-07. The 10-09 experiment is not
  included, because it has no real multi-class data.
  * **11-07 is two thirds of the POWDER matrix.** It has 144,660 of the 215,240 observations at SNR >= 0 dB. Its
    per-link accuracies are close to the 10-23 ones (section 1), so it changes the pooled matrix little.
  * **The same tastes repeat across gains.** Every 11-07 gain carries the same package, so a taste can count once
    per gain that reaches 0 dB.

Rows are row-normalised, with cell values in % and cells under 1% left blank.
""")
code("""
def pooled(env_sets):
    cls = env_sets[0]['classes']
    y = np.concatenate([d['y'] for d in env_sets]); s = np.concatenate([d['snr'] for d in env_sets])
    pred = {r: np.concatenate([d['pred'][r] for d in env_sets]) for r in ROLES}
    m = s >= 0
    return cls, y[m], {r: p[m] for r, p in pred.items()}

def confusion_figure(env, env_sets, fname):
    cls, y, pred = pooled(env_sets)
    k = len(cls)
    big = k > 10
    fig, axes = plt.subplots(1, 3, figsize=(31, 10.8) if big else (17, 5.6))
    for ax, r in zip(axes, ROLES):
        p = pred[r]
        cm = np.zeros((k, k)); np.add.at(cm, (y, p), 1)
        present = cm.sum(1) > 0
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(np.where(present[:, None], cm, np.nan), cmap=SEQ_BLUE, vmin=0, vmax=1); ax.grid(False)
        for i in np.flatnonzero(~present):
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), k, 1, facecolor=GRID, edgecolor='none'))
        for i in np.flatnonzero(present):
            for j in range(k):
                if cm[i, j] >= 0.01:
                    ax.text(j, i, f'{100 * cm[i, j]:.0f}', ha='center', va='center', fontsize=5.5 if big else 9,
                            color='#ffffff' if cm[i, j] > 0.55 else INK)
        lbl = [SHORT.get(c, c) for c in cls]
        ax.set_xticks(range(k), lbl, rotation=90, fontsize=7.5 if big else 9)
        ax.set_yticks(range(k), lbl, fontsize=7.5 if big else 9)
        ax.set(xlabel='predicted', ylabel='true')
        ax.set_title(r, loc='left', pad=22)
        ax.text(0, 1.012, f'accuracy {np.mean(p == y):.1%} over {len(y):,} observations; cell values in %',
                transform=ax.transAxes, fontsize=9, color=INK2, va='bottom')
    fig.suptitle(f'{env}: SNR \\u2265 0 dB', x=0.01, ha='left', fontweight='semibold', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, fname); plt.show()

for j, env in enumerate(['HCRO', 'InH', 'POWDER']):
    env_sets = [d for d in DATA if d['env'] == env and d['in_confusion']]
    print(env, 'test sets:', '; '.join(d['label'] for d in env_sets))
    confusion_figure(env, env_sets, f'2{"abc"[j]}_confusion_{env.lower()}')
""")

md("""
## 3. Accuracy vs SINR per waveform, averaged over environments and splits

For each of the 32 waveforms, there is one line per model. Each point is the mean accuracy over the 32-class test
sets that have at least 20 observations of that waveform in that SINR bin, so every environment and split counts
equally. Those sets are InH packages A and B, POWDER 10-16 Moran and USTAR, and the three POWDER 10-23 links. CMAT
+ AWGN is each set's own-environment CMAT model.

Four waveforms also exist in HCRO: 5G NR, LoRa, NB-IoT and Zigbee. Their panels add HCRO's 6-class models as thin
dashed lines with square markers. HCRO is kept apart from the average for two reasons: its models choose among 6
classes rather than 32, and its SNR is a wideband measure rather than the SINR fit.

`results/per_waveform_acc_vs_sinr.csv` has every point together with the number of sets and observations behind it.

Two things to keep in mind when reading the panels:

* **Default labels at low SNR.** Below about -5 dB each model puts most windows into one fallback class, whatever
  their true class. The fallback class then shows high low-SNR "accuracy" that is not recognition.

  | model | 32-class fallback (share of windows below -5 dB) | HCRO fallback | inflated low-SNR points |
  |---|---|---|---|
  | Baseline | WiFi-11ax (78%) | 5G NR | WiFi-11ax at 60%; HCRO 5G NR at 92% (−7.5 dB) |
  | Baseline + AWGN | Pulsed-CW (79%) | LoRa | Pulsed-CW at 47% |
  | CMAT + AWGN | FHFM-Generic (47%) or Pulsed-CW (38%) | SSM | FHFM-Generic at 70% |

* **HCRO 5G NR falls with SNR for the two baselines.** This is not a binning error, and SNR is not the cause.
  * **Each SNR bin is a few captures.** Each of HCRO's 8 5G NR captures sits at a nearly fixed SNR, so the bins
    mostly hold different captures. Baseline + AWGN gets 98% of the 7 dB capture (1320) and 78% of the 19.5 dB one
    (1840). It gets only 13% of the 15 dB capture (1245) and 35% of the 23.7 dB one (0845 at 279 s), calling the
    rest OFDM.
  * **Within one capture, higher SNR means a fuller frame.** In the one capture that spans 6-26 dB (0845 at
    371 s), the weaker windows cover about 60% of the band, which is partly loaded 5G NR. The stronger windows
    cover all of it. A fully loaded 5G NR carrier looks like a wide generic OFDM signal, and the baselines then call
    it OFDM: about 80% correct in the weakest quarter, 25-40% in the upper half.
  * **The noise test.** Adding noise to the 5G NR windows above 15 dB, down to 5 dB, leaves Baseline + AWGN at
    38-41%. The cause is the window content, not the SNR.
  * **CMAT is not affected.** It gets 91-100% on these captures. The exception is 1340, which has smart-meter
    interference.
""")
code("""
EDGES = np.arange(-10, 25.1, 5)
XS = (EDGES[:-1] + EDGES[1:]) / 2
S32 = [d for d in DATA if d['family'] == '32']
HCRO = next(d for d in DATA if d['name'] == 'HCRO captures')
MIN_N = 20
HLS = {'Baseline': (0, (1, 1.5)), 'Baseline + AWGN': (0, (4, 2)), 'CMAT + AWGN': (0, (4, 2))}   # HCRO overlay dashes

def curve(sets, cname, role):
    vals = np.full((len(sets), len(XS)), np.nan); nobs = np.zeros(len(XS), int)
    for j, d in enumerate(sets):
        if cname not in d['classes']:
            continue
        i = d['classes'].index(cname)
        y, s, p = d['y'], d['snr'], d['pred'][role]
        for b, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
            m = (y == i) & (s >= lo) & (s < hi)
            if m.sum() >= MIN_N:
                vals[j, b] = np.mean(p[m] == i); nobs[b] += m.sum()
    with np.errstate(all='ignore'):
        return np.nanmean(vals, 0), (~np.isnan(vals)).sum(0), nobs

rows = []
fig, axes = plt.subplots(8, 4, figsize=(17, 27), sharex=True, sharey=True)
inv32 = {v: k for k, v in HCRO_TO_32.items()}
for ax, c in zip(axes.ravel(), CLASSES32):
    for r in ROLES:
        a, ns, no = curve(S32, c, r)
        st = STYLE[r]
        ax.plot(XS, a, ls=st['ls'], marker=st['marker'], color=st['color'], mfc=st['mfc'], mec=st['color'], ms=5, mew=1.3, lw=1.8)
        rows += [dict(waveform=c, model=r, source='32-class sets, mean', sinr_bin=f'{lo:g} to {hi:g}', acc=v, sets=n, observations=o)
                 for lo, hi, v, n, o in zip(EDGES[:-1], EDGES[1:], a, ns, no)]
        if c in inv32:
            h, hn, ho = curve([HCRO], inv32[c], r)
            ax.plot(XS, h, ls=HLS[r], marker='s', color=st['color'], mfc=SURFACE, mec=st['color'], ms=4, mew=1.1, lw=1.0)
            rows += [dict(waveform=c, model=r, source='HCRO, 6-class', sinr_bin=f'{lo:g} to {hi:g}', acc=v, sets=n, observations=o)
                     for lo, hi, v, n, o in zip(EDGES[:-1], EDGES[1:], h, hn, ho)]
    ax.set_title(SHORT.get(c, c), fontsize=10.5)
    ax.set(ylim=(0, 1.03), xlim=(-10, 25)); ax.set_xticks(EDGES); ax.yaxis.set_major_formatter(PCT)
    ax.tick_params(labelsize=8)
for ax in axes[-1]:
    ax.set_xlabel('window SINR, dB')
for ax in axes[:, 0]:
    ax.set_ylabel('accuracy')
key = [plt.Line2D([], [], ls=STYLE[r]['ls'], marker=STYLE[r]['marker'], color=STYLE[r]['color'], mfc=STYLE[r]['mfc'],
                  mec=STYLE[r]['color'], ms=6, lw=1.8, label=f'{r}, mean over 32-class sets') for r in ROLES] + \\
      [plt.Line2D([], [], ls=HLS[r], marker='s', color=STYLE[r]['color'], mfc=SURFACE, mec=STYLE[r]['color'], ms=5, lw=1.0,
                  label=f'{r}, HCRO 6-class') for r in ROLES]
fig.legend(handles=key, loc='upper right', ncol=2, fontsize=9.5, bbox_to_anchor=(1.0, 1.005))
fig.suptitle('Accuracy vs SINR per waveform', x=0.01, y=1.0, ha='left', fontweight='semibold', fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.975)); save(fig, '3_per_waveform_acc_vs_sinr'); plt.show()
pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, 'per_waveform_acc_vs_sinr.csv'), index=False)
""")

md("""
The same averages as a table: each model's accuracy per waveform over all SINR bins from -10 to 25 dB (the mean of the
bin values), and the CMAT + AWGN gain over Baseline + AWGN.
""")
code("""
pw = pd.DataFrame(rows)
pw = pw[pw.source == '32-class sets, mean'].groupby(['waveform', 'model']).acc.mean().unstack()[ROLES].reindex(CLASSES32)
pw['CMAT gain over Baseline + AWGN'] = pw['CMAT + AWGN'] - pw['Baseline + AWGN']
display(pw.style.format('{:.1%}', na_rep='-').background_gradient(cmap=SEQ_BLUE, subset=ROLES, vmin=0, vmax=1))
""")

md("""
## 4. POWDER 2026-11-07: TX-gain sweep

On 2026-11-07 the full package A was sent over the 2026-10-23 links at a sweep of TX gain settings, 5 dB apart. The
data is in `/mnt/hdd/wireless_waveforms/powder_1107_cleaned`.

| link | receiver | TX gains, dB | arrays |
|---|---|---|---|
| Moran -> USTAR roof | X310 | 40-75 | 9,462 |
| EBC -> Guesthouse | B210 | 55-75 (55: 7 of 11 chunks) | 5,494 |
| Guesthouse -> EBC | B210 | 60-75 | 4,732 |

* **Sounding:** 3 captures of 15 frames per link, sent at TX gain 80 dB, gave a new channel library,
  `/mnt/hdd/CMAT_channels/POWDER_1107` (135 estimates, README inside).
* **CMAT + AWGN** here is the new model trained with those channels (`p1107_cmat`). It uses the same recipe as the
  10-23 model: AWGN 0-30 dB and the physical channel mapping. Baseline and Baseline + AWGN are the same InH models as
  above.
* **TX gain is a device setting, not calibrated power.** The plots therefore also give each gain's median window
  SINR.
* **The sweep separates SNR from signal content.** Every gain carries the same tastes, so accuracy vs gain and vs
  SINR on one link change only the signal level. In HCRO, by contrast, each SNR bin was a different capture.

The test windows follow the same rules as the other 32-class sets: up to 8 per array, where the source is active,
with the 9-tap SINR fit.
""")
code("""
P11_DIR = os.path.join(EXP, os.pardir, 'powder1107_cmat', 'results')
P11_RUNS = {'Baseline': 'inh_noaug', 'Baseline + AWGN': 'inh_baseline', 'CMAT + AWGN': 'p1107_cmat',
            'Random phase only': 'inh_phase', 'CMAT, 10-23 channels': 'p1023_cmat',
            'CMAT, 10-09 channels, AWGN -10-30': 'ota_lowsnr_cmat'}
P11_META = np.load(os.path.join(P11_DIR, 'test_meta.npz'))
P11_TAGS = {'x310': 'Moran \\u2192 USTAR roof', 'ebc_gh': 'EBC \\u2192 Guesthouse', 'gh_ebc': 'Guesthouse \\u2192 EBC'}
LINKCOL = {'x310': '#6250d6', 'ebc_gh': '#e87ba4', 'gh_ebc': '#008300'}   # as in compare_1023.ipynb
P11 = {}
for t in P11_TAGS:
    P11[t] = dict(y=P11_META[f'{t}_label'], snr=P11_META[f'{t}_sinr_db'], gain=P11_META[f'{t}_tx_gain'],
                  pred={k: np.load(os.path.join(P11_DIR, f'preds_{v}.npz'))[f'real_{t}_p'] for k, v in P11_RUNS.items()
                        if os.path.exists(os.path.join(P11_DIR, f'preds_{v}.npz'))})
GAINS = {t: np.unique(d['gain']) for t, d in P11.items()}
med_sinr = lambda t, g: np.median(P11[t]['snr'][P11[t]['gain'] == g])

fig, ax = plt.subplots(figsize=(10, 4))
for t, d in P11.items():
    g = GAINS[t]
    q = np.array([np.percentile(d['snr'][d['gain'] == v], [10, 50, 90]) for v in g])
    ax.fill_between(g, q[:, 0], q[:, 2], color=LINKCOL[t], alpha=0.15, lw=0)
    ax.plot(g, q[:, 1], marker='o', color=LINKCOL[t], label=P11_TAGS[t], ms=6)
ax.set(title='Window SINR vs TX gain', xlabel='TX gain, dB', ylabel='window SINR, dB'); ax.set_xticks(np.arange(40, 76, 5))
ax.legend(loc='upper left', fontsize=9)
fig.tight_layout(); save(fig, '4a_sinr_vs_gain'); plt.show()
print('Line: median window SINR; band: 10th-90th percentile.')
""")

md("""
### Accuracy vs TX gain

The models on each link. Under each TX gain, the second line is that gain's median window SINR.
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), sharey=True)
for ax, (t, d) in zip(axes, P11.items()):
    g = GAINS[t]
    for r in ROLES:
        if r not in d['pred']:
            continue
        a = [np.mean(d['pred'][r][d['gain'] == v] == d['y'][d['gain'] == v]) for v in g]
        st = STYLE[r]
        ax.plot(g, a, ls=st['ls'], marker=st['marker'], color=st['color'], mfc=st['mfc'], mec=st['color'], ms=6, mew=1.5, label=r)
    ax.set_xticks(g, [f'{v}\\n{med_sinr(t, v):.0f} dB' for v in g], fontsize=8)
    ax.set(title=P11_TAGS[t], xlabel='TX gain, dB', ylim=(0, 1.02)); ax.yaxis.set_major_formatter(PCT)
axes[0].set_ylabel('accuracy'); axes[0].legend(loc='upper left', fontsize=8.5)
fig.tight_layout(); save(fig, '4b_acc_vs_gain'); plt.show()

rows = {}
for t, d in P11.items():
    for v in GAINS[t]:
        m = d['gain'] == v
        rows[(P11_TAGS[t], int(v))] = {'median SINR, dB': med_sinr(t, v), 'observations': int(m.sum()),
                                       **{k: np.mean(p[m] == d['y'][m]) for k, p in d['pred'].items()}}
gt = pd.DataFrame(rows).T
gt.index.names = ['link', 'TX gain, dB']
mcols = [k for k in P11_RUNS if k in gt.columns]
display(gt.style.format({**{k: '{:.1%}' for k in mcols}, 'median SINR, dB': '{:.1f}', 'observations': '{:,.0f}'})
        .background_gradient(cmap=SEQ_BLUE, subset=mcols, vmin=0, vmax=1)
        .set_caption('Accuracy per link and TX gain; the columns after CMAT + AWGN are reference models'))
gt.to_csv(os.path.join(RESULTS_DIR, 'power_sweep_by_gain.csv'))
""")

md("""
### Accuracy vs SINR within the sweep

The same windows binned by window SINR rather than by gain, pooled over all gains of a link. Bins with fewer than 200
observations are not plotted.
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6), sharey=True)
for ax, (t, d) in zip(axes, P11.items()):
    n = [((d['snr'] >= lo) & (d['snr'] < hi)).sum() for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    for r in ROLES:
        if r not in d['pred']:
            continue
        a = [np.mean((d['pred'][r] == d['y'])[(d['snr'] >= lo) & (d['snr'] < hi)]) if nn >= 200 else np.nan
             for lo, hi, nn in zip(EDGES[:-1], EDGES[1:], n)]
        st = STYLE[r]
        ax.plot(XS, a, ls=st['ls'], marker=st['marker'], color=st['color'], mfc=st['mfc'], mec=st['color'], ms=6, mew=1.5, label=r)
    ax.set_xticks(XS, [f'{lo:g} to {hi:g}\\nn={nn:,}' for lo, hi, nn in zip(EDGES[:-1], EDGES[1:], n)], fontsize=7.5)
    ax.set(title=P11_TAGS[t], xlabel='window SINR, dB', ylim=(0, 1.02), xlim=(-10, 25)); ax.yaxis.set_major_formatter(PCT)
axes[0].set_ylabel('accuracy'); axes[0].legend(loc='lower right', fontsize=8.5)
fig.tight_layout(); save(fig, '4c_acc_vs_sinr_sweep'); plt.show()
""")

md("""
### Per-waveform accuracy vs TX gain on Moran -> USTAR roof

This is the widest sweep, 40-75 dB. Each cell is one waveform's accuracy at one gain, shown for Baseline + AWGN and
CMAT + AWGN side by side. Cells with fewer than 20 observations are left blank.

* **Per-gain SINR is a median over all waveforms.** The second tick line is that median. The analog waveforms and
  LoRa sit well above it, so they are recognised at lower gains. At gain 40 the median window SINR is about -1 dB for
  SSB-AM and DSB-AM and -6 dB for WBFM and LoRa, against -16 dB over all waveforms.
* **The bright low-gain cells for Pulsed-CW are not recognition.** Pulsed-CW is the fallback label of both models
  (section 3). At gain 40 it takes 60-64% of all predictions, against a 3% true share.
* **DSB-AM under CMAT + AWGN is mostly real.** It scores 93-100% at every gain, against 18-36% for Baseline + AWGN.
  A small part is fallback: at gain 40, 6% of all predictions are DSB-AM against a 2.5% true share.
""")
code("""
d, t = P11['x310'], 'x310'
fig, axes = plt.subplots(1, 2, figsize=(15, 12.5), sharey=True)
for ax, r in zip(axes, ['Baseline + AWGN', 'CMAT + AWGN']):
    if r not in d['pred']:
        continue
    M = np.full((len(CLASSES32), len(GAINS[t])), np.nan)
    for i in range(len(CLASSES32)):
        for j, v in enumerate(GAINS[t]):
            m = (d['y'] == i) & (d['gain'] == v)
            if m.sum() >= 20:
                M[i, j] = np.mean(d['pred'][r][m] == i)
    ax.imshow(M, cmap=SEQ_BLUE, vmin=0, vmax=1, aspect='auto'); ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f'{100 * M[i, j]:.0f}', ha='center', va='center', fontsize=7.5,
                        color='#ffffff' if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(GAINS[t])), [f'{v}\\n{med_sinr(t, v):.0f} dB' for v in GAINS[t]], fontsize=8)
    ax.set_yticks(range(len(CLASSES32)), [SHORT.get(c, c) for c in CLASSES32], fontsize=8.5)
    ax.set(xlabel='TX gain, dB'); ax.set_title(r, loc='left')
fig.suptitle('Moran \\u2192 USTAR roof: accuracy per waveform and TX gain, %', x=0.01, ha='left', fontweight='semibold', fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.97)); save(fig, '4d_per_waveform_vs_gain_x310'); plt.show()
""")

md("""
### Findings

* **CMAT + AWGN beats Baseline + AWGN at every gain on every link.** At the top gain it scores 95% vs 66% on Moran ->
  USTAR roof, 89% vs 61% on EBC -> Guesthouse and 87% vs 58% on Guesthouse -> EBC. From 0 dB window SINR up, CMAT +
  AWGN is at 90-100% on all three links, while Baseline + AWGN stays at 60-77%.
* **The 11-07 channels add nothing over random phase.** Random phase only and CMAT with the 10-23 channels score within
  2 points of CMAT + AWGN at every gain. These links are nearly flat, as found on 10-23 (`../powder1023_cmat`).
* **The model trained with AWGN down to -10 dB is best at the lowest gains but tops out early.** It scores 39-44% in
  the -10 to -5 dB bin, against 17-19% for CMAT + AWGN, but reaches only 81% at the top X310 gain, against 95%.
""")

nbf.write(nb, os.path.join(EXP, 'compare_all.ipynb'))
print('wrote notebook')
