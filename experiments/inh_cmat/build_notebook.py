"""Generate compare_inh.ipynb: T-PRIME baseline vs CMAT on the InH indoor over-the-air dataset.

Reads results/results.json, results/preds_*.npz and results/test_meta.npz (eval_inh.py), the channel library
(/mnt/hdd/CMAT_channels/InH/index.csv) and the training histories (checkpoints/*/history.json).
"""
import os
import nbformat as nbf

EXP = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook()
nb.metadata['kernelspec'] = {'name': 'tprime', 'display_name': 'Python (tprime venv)', 'language': 'python'}  # ~/venvs/tprime
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# T-PRIME baseline vs CMAT on the InH indoor over-the-air dataset

The InH campaign transmitted the `wireless_waveforms` library (32 classes, 1,060 tastes in package A) from a 30.72 MS/s
USRP at 915 MHz to an N320 receiver in the lab. There were 13 runs with different geometry: 2.2-9.1 m, LOS/NLOS,
reflectors, blockage and one moving run. Each package starts with an OFDM sounding header (533 frames of the
MathWorks OFDM frame), which gives the channel measurements. `/mnt/hdd/waveform_datasets/InH_cleaned` holds every taste cut back out
of the captures at its native sample rate, aligned sample-for-sample with its source array.

* **Synthetic training set**: 4,000 windows per class (1024 samples, native sample rate) from the transmitted
  library tastes, i.e. package A's payloads.
* **Baseline**: T-PRIME (6 layers, slice 64, sequence 16) on the synthetic windows + AWGN 0-30 dB.
* **CMAT**: the same plus a measured InH channel per window before the AWGN. The windows are at native rates
  (96 kHz-40 MHz), so the channel is applied with `--chan_mapping physical`. That samples the measured 15 kHz
  response at each FFT bin's true frequency (`fs`/1024 spacing). A 192 kHz window therefore sees an almost flat
  slice, and a 30.72 MS/s window sees the full measured selectivity.
* **CMAT, held-out runs**: two models whose channel libraries hold only half the runs (folds X and Y). Each real
  window is scored by the model that never saw its run's channels (`inh_cmat_oof`).
* **CMAT, original FFT mapping**: `apply_channel_via_fft` as published. It assumes 30.72 MS/s windows, so at
  native rates it imposes the whole 18 MHz response on every window, whatever its bandwidth.
* **Random phase only**: an ablation where the channel is flat with a random phase. It separates the benefit of
  the *measured* channels from that of any random rotation.

**Test sets.** Real windows are 1024 samples at native rate, drawn where the aligned source holds signal.
* **Package A**: 82,668 windows, 6 per taste file, all 32 classes. These carry the same payloads as training,
  so A measures the channel and hardware gap alone.
* **Package B**: 38,664 windows, 24 per file, 25 classes. Its payloads are independent of the training set.

Per-window **SINR** comes from a least-squares fit of the aligned source through a 9-tap FIR. It counts noise,
interference, distortion and timing error. Accuracy counts every transformer observation (2 per window).
""")

code("""
import json, os
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

EXP = __EXP__
RESULTS_DIR = os.environ.get('INH_RESULTS', os.path.join(EXP, 'results'))
FIG_DIR = os.path.join(RESULTS_DIR, 'figures'); os.makedirs(FIG_DIR, exist_ok=True)
import sys; sys.path.insert(0, EXP)
from inh_common import CLASSES, GROUP, SCENARIO, SCENARIO_SHORT, FOLDS, RUNS, CHANNELS as CHAN_DIR
MODELS = {  # display name -> run name in results.json
    'Baseline': 'inh_baseline', 'Random phase only': 'inh_phase', 'CMAT': 'inh_cmat',
    'CMAT, held-out runs': 'inh_cmat_oof', 'CMAT, original FFT mapping': 'inh_cmat_fft'}
RES = json.load(open(os.path.join(RESULTS_DIR, 'results.json')))
MODELS = {k: v for k, v in MODELS.items() if v in RES}
PRED = {k: np.load(os.path.join(RESULTS_DIR, f'preds_{v}.npz')) for k, v in MODELS.items()}
META = np.load(os.path.join(RESULTS_DIR, 'test_meta.npz'))
IDX = pd.read_csv(os.path.join(CHAN_DIR, 'index.csv'), dtype={'run': str})
SHORT = {'WiFi-802.11n-HT-Mixed': 'WiFi-11n', 'WiFi-802.11ax-HE-SU': 'WiFi-11ax', 'WiFi-802.11g': 'WiFi-11g',
         'WiFi-802.11b': 'WiFi-11b', 'Zigbee-802.15.4-OQPSK': 'Zigbee', 'Phase-Coded-Binary': 'PhaseCoded-Bin',
         'Polyphase-Coded': 'Polyphase'}
LBL = [SHORT.get(c, c) for c in CLASSES]
""".replace('__EXP__', repr(EXP)))

code("""
# --- style: reference palette slots fixed per model, recessive axes, text in ink colours ---
INK, INK2, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
COLORS = {'Baseline': '#2a78d6', 'CMAT': '#eb6834', 'CMAT, held-out runs': '#1baf7a',
          'CMAT, original FFT mapping': '#eda100', 'Random phase only': '#e87ba4'}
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

def grouped_bars(ax, groups, series, values, fmt='{:.0%}', labels=True):
    n, x = len(series), np.arange(len(groups))
    w = 0.8 / n
    for i, s in enumerate(series):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, values[s], w, color=COLORS[s], label=s, edgecolor=SURFACE, linewidth=1.5)
        if labels:
            for b, v in zip(bars, values[s]):
                if not np.isnan(v):
                    ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 2),
                                textcoords='offset points', ha='center', va='bottom', fontsize=7, color=INK2)
    ax.set_xticks(x, groups)
""")

md("""
## 1. The InH channel library

There is one LS estimate per 4th header frame, over the 13 known symbols of the frame. CIR taps outside
[-16, 256) samples are zeroed and each estimate is scaled to unit mean power. This is the receiver from the
POWDER experiment, in `experiments/common/ofdm_sounding.py`.
The header SNR is the wideband (30.72 MS/s) SNR of the header against the frame-consistency noise floor.
Every taste was sent at the header's burst RMS, so each taste's SNR at its native rate is roughly the header SNR
plus 10*log10(30.72 MHz / fs).
""")
code("""
runs = (IDX.groupby(['run', 'package'])
           .agg(scenario=('scenario', 'first'), estimates=('file', 'size'), header_snr_db=('header_wb_snr_db', 'first'),
                est_snr_db=('snr_db', 'median'), rms_delay_ns=('rms_delay_ns', 'median'),
                std_absH_db=('std_absH_db', 'median')).reset_index())
runs['run'] = pd.Categorical(runs.run, RUNS, ordered=True)
display(runs.sort_values(['run', 'package']).set_index(['run', 'package'])
            .style.format({'header_snr_db': '{:.1f}', 'est_snr_db': '{:.1f}', 'rms_delay_ns': '{:.0f}', 'std_absH_db': '{:.1f}'}))

f_mhz = np.r_[np.arange(-600, 0), np.arange(1, 601)] * 15e-3
fig, axes = plt.subplots(3, 5, figsize=(16, 8), sharex=True, sharey=True)
for ax, run in zip(axes.flat, RUNS):
    for pkg, col in (('A', '#2a78d6'), ('B', '#eb6834')):
        g = IDX[(IDX.run == run) & (IDX.package == pkg) & IDX.used]
        H = np.stack([sio.loadmat(os.path.join(CHAN_DIR, 'all', f))['chanEstCurrent'].ravel() for f in g.file])
        db = 20 * np.log10(np.abs(H) + 1e-9)
        ax.fill_between(f_mhz, np.percentile(db, 10, 0), np.percentile(db, 90, 0), color=col, alpha=0.2, lw=0)
        ax.plot(f_mhz, np.median(db, 0), color=col, lw=1, label=f'package {pkg}')
    ax.set_title(f'run {run}: {SCENARIO_SHORT[run]}', fontsize=9); ax.set_ylim(-15, 8)
for ax in axes.flat[len(RUNS):]:
    ax.axis('off')
axes[0, 0].legend(fontsize=7, loc='lower left')
fig.supxlabel('frequency offset, MHz', color=INK2); fig.supylabel('|H|, dB (unit mean power)', color=INK2)
fig.tight_layout(); save(fig, '1_channels'); plt.show()
""")

md("## 2. Training curves")
code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for k, run in list(MODELS.items()) + [('CMAT fold X', 'inh_cmat_foldX'), ('CMAT fold Y', 'inh_cmat_foldY')]:
    p = os.path.join(EXP, 'checkpoints', run, 'history.json')
    if run == 'inh_cmat_oof' or not os.path.exists(p):
        continue
    h = pd.DataFrame(json.load(open(p)))
    best = h.loc[h.val_loss.idxmin()]
    col = COLORS.get(k, COLORS['CMAT, held-out runs'])
    ls = ':' if k.startswith('CMAT fold') else '-'
    for ax, c in zip(axes, ('val_loss', 'val_acc')):
        ax.plot(h.epoch, h[c], ls, color=col, label=k, lw=1.5)
        ax.plot(best.epoch, best[c], 'o', ms=7, color=col, mec=SURFACE, mew=2)
axes[0].set(title='Validation loss', xlabel='epoch', yscale='log')
axes[1].set(title='Validation accuracy', xlabel='epoch'); axes[1].yaxis.set_major_formatter(PCT)
axes[1].legend(loc='lower right', fontsize=8)
fig.text(0.01, -0.03, "Validation uses each run's own augmentation, so the curves are not comparable across runs. "
         'Dots mark the saved (best-loss) checkpoint.', fontsize=8, color=MUTED)
fig.tight_layout(); save(fig, '2_training_curves'); plt.show()
""")

md("""
## 3. Headline

Synthetic validation (clean, AWGN 0-30 dB, and through the measured channels), then the real windows of packages
A and B. Balanced accuracy is the mean of the per-class recalls.
""")
code("""
def g(k, path):
    r = RES[MODELS[k]]
    for p in path:
        if p not in r:
            return np.nan
        r = r[p]
    return r
metrics = {'val clean': ('val_clean', 'acc'), 'val AWGN': ('val_awgn', 'acc'), 'val measured channels': ('val_cmat', 'acc'),
           'real A': ('real_A', 'all', 'acc'), 'real A, SINR \\u2265 10 dB': ('real_A', 'sinr_ge_10dB', 'acc'),
           'real B': ('real_B', 'all', 'acc'), 'real B, SINR \\u2265 10 dB': ('real_B', 'sinr_ge_10dB', 'acc')}
head = pd.DataFrame({k: {m: g(k, p) for m, p in metrics.items()} for k in MODELS})
fig, ax = plt.subplots(figsize=(15, 4.4))
grouped_bars(ax, [m.replace(', ', '\\n') for m in metrics], list(MODELS), {k: head[k].values for k in MODELS})
ax.set_ylim(0, 1.08); ax.yaxis.set_major_formatter(PCT); ax.set_ylabel('accuracy')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=len(MODELS), fontsize=8)
ax.set_title('Accuracy by test set')
fig.tight_layout(); save(fig, '3_headline'); plt.show()
bal = pd.DataFrame({k: {'real A balanced': g(k, ('real_A', 'all', 'balanced_acc')),
                        'real B balanced': g(k, ('real_B', 'all', 'balanced_acc'))} for k in MODELS})
display(pd.concat([head, bal]).style.format('{:.1%}', na_rep='-'))
""")

md("""
## 4. Accuracy vs SINR

Real windows binned by their measured SINR. Bins with fewer than 300 observations are not plotted.
""")
code("""
edges = np.array([-10, -5, 0, 5, 10, 15, 20, 25, 30, 35])
centers = (edges[:-1] + edges[1:]) / 2
fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), sharey=True)
for ax, pkg in zip(axes, 'AB'):
    y, s = META[f'{pkg}_y'], META[f'{pkg}_sinr']
    for k in MODELS:
        p = PRED[k][f'real_{pkg}_p']
        acc, n = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (s >= lo) & (s < hi)
            n.append(m.sum()); acc.append((p[m] == y[m]).mean() if m.sum() >= 300 else np.nan)
        ax.plot(centers, acc, '-o', color=COLORS[k], ms=6, mec=SURFACE, mew=1.5, label=k)
    ax.set_xticks(centers, [f'{lo:g} to {hi:g}\\nn={nn}' for lo, hi, nn in zip(edges[:-1], edges[1:], n)], fontsize=7.5)
    ax.set(title=f'Package {pkg}', xlabel='window SINR, dB', ylim=(0, 1.02)); ax.yaxis.set_major_formatter(PCT)
axes[0].set_ylabel('accuracy'); axes[0].legend(loc='upper left', fontsize=8)
fig.tight_layout(); save(fig, '4_acc_vs_sinr'); plt.show()
""")

md("""
## 5. Accuracy per run

Package A, all windows. The held-out-runs CMAT scores each run with the fold model that never saw that run's
channels.
""")
code("""
fig, ax = plt.subplots(figsize=(15, 4.4))
vals = {k: [RES[MODELS[k]]['real_A']['by_run'][r]['acc'] for r in RUNS] for k in MODELS}
grouped_bars(ax, [f'{r}\\n{SCENARIO_SHORT[r]}'.replace(', ', '\\n') for r in RUNS], list(MODELS), vals, labels=False)
ax.set_ylim(0, 1.0); ax.yaxis.set_major_formatter(PCT); ax.set_ylabel('accuracy, package A')
ax.tick_params(axis='x', labelsize=7)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.26), ncol=len(MODELS), fontsize=8)
ax.set_title('Real accuracy per run')
fig.tight_layout(); save(fig, '5_per_run'); plt.show()
tbl = pd.DataFrame({k: vals[k] for k in MODELS}, index=RUNS)
tbl.insert(0, 'median SINR, dB', [RES['inh_baseline']['real_A']['by_run'][r]['median_sinr_db'] for r in RUNS])
tbl.insert(0, 'scenario', [SCENARIO[r] for r in RUNS])
display(tbl.style.format({k: '{:.1%}' for k in MODELS} | {'median SINR, dB': '{:.1f}'}))
""")

md("""
## 6. Per-class recall

Package A at SINR >= 10 dB, and the groups (protocols, digital modulations, analog, radar) over all windows.
""")
code("""
y, s = META['A_y'], META['A_sinr']
mk = s >= 10
fig, ax = plt.subplots(figsize=(17, 4.6))
vals = {k: [(PRED[k]['real_A_p'][mk & (y == i)] == i).mean() for i in range(len(CLASSES))] for k in MODELS}
grouped_bars(ax, LBL, list(MODELS), vals, labels=False)
ax.set_ylim(0, 1.05); ax.yaxis.set_major_formatter(PCT); ax.set_ylabel('recall')
ax.tick_params(axis='x', rotation=60, labelsize=8)
for t in ax.get_xticklabels():
    t.set_ha('right')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.38), ncol=len(MODELS), fontsize=8)
ax.set_title('Package A per-class recall, SINR \\u2265 10 dB')
fig.tight_layout(); save(fig, '6a_per_class'); plt.show()
per = pd.DataFrame(vals, index=CLASSES)
per.insert(0, 'group', [GROUP[c] for c in CLASSES])
display(per.style.format({k: '{:.1%}' for k in MODELS}))
grp = pd.DataFrame({k: RES[MODELS[k]]['real_A']['all']['per_group'] for k in MODELS})
grpB = pd.DataFrame({k: RES[MODELS[k]]['real_B']['all']['per_group'] for k in MODELS})
display(pd.concat({'package A': grp, 'package B': grpB}).style.format('{:.1%}'))
""")

md("""
## 7. Confusions

Row-normalised confusion matrices on package A at SINR >= 10 dB, followed by the largest off-diagonal entries.
""")
code("""
def conf(y, p):
    cm = np.zeros((len(CLASSES), len(CLASSES)))
    np.add.at(cm, (y, p), 1)
    return cm / np.maximum(cm.sum(1, keepdims=True), 1)
keys = [k for k in ('Baseline', 'CMAT') if k in MODELS]
fig, axes = plt.subplots(1, len(keys), figsize=(9 * len(keys), 8.5))
for ax, k in zip(np.atleast_1d(axes), keys):
    cm = conf(y[mk], PRED[k]['real_A_p'][mk])
    ax.imshow(cm, cmap=SEQ_BLUE, vmin=0, vmax=1); ax.grid(False)
    ax.set_xticks(range(len(CLASSES)), LBL, rotation=90, fontsize=7); ax.set_yticks(range(len(CLASSES)), LBL, fontsize=7)
    ax.set(title=k, xlabel='predicted', ylabel='true')
fig.tight_layout(); save(fig, '7_confusion'); plt.show()
rows = []
for k in keys:
    cm = conf(y[mk], PRED[k]['real_A_p'][mk]); np.fill_diagonal(cm, 0)
    for i, j in zip(*np.unravel_index(np.argsort(cm, axis=None)[::-1][:12], cm.shape)):
        rows.append({'model': k, 'true': CLASSES[i], 'predicted': CLASSES[j], 'fraction of true class': cm[i, j]})
display(pd.DataFrame(rows).style.format({'fraction of true class': '{:.1%}'}))
""")

md("""
## 8. Package A vs package B

B uses payloads the models never trained on. A drop from A to B on the 25 shared classes measures how much a
model leans on the exact training payloads, as opposed to the channel.

The drop is concentrated in the linear digital modulations (QPSK, 8PSK, QAM16, QAM64). There it holds for every B
taste, including those whose parameters match their A twin exactly. Every A modulation taste is cut from the same
master payload stream, so the models appear to recognise those specific symbol sequences. For these classes, A
overstates accuracy and B is the honest test.
""")
code("""
yb = META['B_y']
shared = sorted(set(yb))
rows = {}
for k in MODELS:
    pa, pb = PRED[k]['real_A_p'], PRED[k]['real_B_p']
    a_acc = np.mean([(pa[(y == i)] == i).mean() for i in shared])
    b_acc = np.mean([(pb[(yb == i)] == i).mean() for i in shared])
    rows[k] = {'A, 25 shared classes (balanced)': a_acc, 'B (balanced)': b_acc, 'B - A': b_acc - a_acc}
display(pd.DataFrame(rows).style.format('{:.1%}'))
""")

md("""
## 9. Training without AWGN: confusions and accuracy over the full SINR range

`inh_noaug` is trained on the clean synthetic windows only, with no AWGN and no channels (like the HCRO `noaug`
run). It is compared with the AWGN baseline and with CMAT using all 13 runs' channels. The confusion matrices are
package A at SINR >= 10 dB, row-normalised, with cells under 1% left blank. The accuracy plot uses every real
window, with the sparse tails pooled into one bin each side.
""")
code("""
SEC9 = {'Baseline, synthetic + AWGN': 'inh_baseline', 'Baseline, synthetic only': 'inh_noaug',
        'CMAT, all 13 runs': 'inh_cmat'}
SEC9 = {k: v for k, v in SEC9.items() if v in RES}
P9 = {k: np.load(os.path.join(RESULTS_DIR, f'preds_{v}.npz')) for k, v in SEC9.items()}
# the no-AWGN model is a training variant of the baseline: same hue, dashed line, hollow square markers
STYLE9 = {'Baseline, synthetic + AWGN': dict(color=COLORS['Baseline'], ls='-', marker='o', mfc=COLORS['Baseline']),
          'Baseline, synthetic only': dict(color=COLORS['Baseline'], ls='--', marker='s', mfc=SURFACE),
          'CMAT, all 13 runs': dict(color=COLORS['CMAT'], ls='-', marker='o', mfc=COLORS['CMAT'])}
LABEL9 = {'Baseline, synthetic + AWGN': 'Baseline + AWGN', 'Baseline, synthetic only': 'Baseline, no AWGN',
          'CMAT, all 13 runs': 'CMAT'}
y, s = META['A_y'], META['A_sinr']
mk = s >= 10
LETTER9 = {'inh_baseline': 'a', 'inh_noaug': 'b', 'inh_cmat': 'c'}   # fixed figure names per model
for k, P in P9.items():
    p = P['real_A_p'][mk]
    cm = conf(y[mk], p)
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.imshow(cm, cmap=SEQ_BLUE, vmin=0, vmax=1); ax.grid(False)
    for r in range(len(CLASSES)):
        for c in range(len(CLASSES)):
            if cm[r, c] >= 0.01:
                ax.text(c, r, f'{100 * cm[r, c]:.0f}', ha='center', va='center', fontsize=6,
                        color='#ffffff' if cm[r, c] > 0.55 else INK)
    ax.set_xticks(range(len(CLASSES)), LBL, rotation=90, fontsize=8); ax.set_yticks(range(len(CLASSES)), LBL, fontsize=8)
    ax.set(xlabel='predicted', ylabel='true')
    ax.set_title(k, loc='left', pad=24)
    ax.text(0, 1.012, f'Package A, SINR \\u2265 10 dB, accuracy {np.mean(p == y[mk]):.1%} over {mk.sum():,} observations; '
            'cell values in %', transform=ax.transAxes, fontsize=9, color=INK2, va='bottom')
    fig.tight_layout(); save(fig, f'9{LETTER9[SEC9[k]]}_confusion_{SEC9[k]}'); plt.show()
""")
code("""
edges = np.array([-30, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30, 35, 45])   # every window; sparse tails pooled
xs = np.arange(len(edges) - 1)
names = [f'< {edges[1]:g}'] + [f'{lo:g} to {hi:g}' for lo, hi in zip(edges[1:-2], edges[2:-1])] + [f'\\u2265 {edges[-2]:g}']
fig, axes = plt.subplots(1, 2, figsize=(18, 4.8), sharey=True)
for ax, pkg in zip(axes, 'AB'):
    yy, ss = META[f'{pkg}_y'], META[f'{pkg}_sinr']
    n = [((ss >= lo) & (ss < hi)).sum() for lo, hi in zip(edges[:-1], edges[1:])]
    ends = []
    for k, P in P9.items():
        p = P[f'real_{pkg}_p']
        acc = [(p == yy)[(ss >= lo) & (ss < hi)].mean() if nn else np.nan for (lo, hi), nn in zip(zip(edges[:-1], edges[1:]), n)]
        st = STYLE9[k]
        ax.plot(xs, acc, ls=st['ls'], marker=st['marker'], color=st['color'], mfc=st['mfc'], mec=st['color'],
                ms=7, mew=1.6, lw=2, label=k)
        last = np.flatnonzero(~np.isnan(acc))[-1]
        ends.append([acc[last], xs[last], LABEL9[k]])
    ends.sort()
    for i in range(1, len(ends)):                       # keep end labels at least 5.5 points apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.055)
    for yv, xv, t in ends:
        ax.annotate(t, (xv, yv), xytext=(9, 0), textcoords='offset points', va='center', fontsize=8, color=INK2)
    ax.set_xticks(xs, [f'{nm}\\nn={nn:,}' for nm, nn in zip(names, n)], fontsize=7)
    ax.set(title=f'Package {pkg}', xlabel='window SINR, dB', ylim=(0, 1.02), xlim=(-0.5, len(xs) + 1.4))
    ax.yaxis.set_major_formatter(PCT)
axes[0].set_ylabel('accuracy'); axes[0].legend(loc='lower center', fontsize=8)
fig.suptitle('Accuracy vs SINR over the full range', x=0.01, ha='left', fontweight='semibold')
fig.tight_layout(); save(fig, '9d_acc_vs_sinr_full'); plt.show()
rows = {k: {nm: (P[f'real_A_p'] == META['A_y'])[(META['A_sinr'] >= lo) & (META['A_sinr'] < hi)].mean()
            for nm, lo, hi in zip(names, edges[:-1], edges[1:])} for k, P in P9.items()}
display(pd.DataFrame(rows).T.style.format('{:.1%}').set_caption('Package A accuracy per SINR bin'))
""")

md("""
## 10. Package A vs B confusions at low, medium and high SINR

These are for CMAT trained with all 13 runs' channels. The bands are SINR 0-5 dB (low), 10-15 dB (medium) and
25 dB and above (high). Rows are row-normalised, with cell values in % and cells under 1% left blank. A row is
greyed out when the package has no windows of that class in the band. Package B has no radar or CW tastes at all,
and low-rate classes such as DSB-AM and LoRa rarely fall in the low band. The class positions are the same in
every matrix. Package A uses all its tastes; for a like-for-like comparison on the same parameters, see
`results/ab_payload_overlap_by_class.csv`.
""")
code("""
BANDS = {'low': (0, 5), 'medium': (10, 15), 'high': (25, 100)}
P10 = np.load(os.path.join(RESULTS_DIR, 'preds_inh_cmat.npz'))
band_label = lambda lo, hi: f'SINR {lo} to {hi} dB' if hi < 100 else f'SINR \\u2265 {lo} dB'
rows10 = {}
for j, (name, (lo, hi)) in enumerate(BANDS.items()):
    fig, axes = plt.subplots(1, 2, figsize=(21, 10.2))
    for ax, pkg in zip(axes, 'AB'):
        y, s, p = META[f'{pkg}_y'], META[f'{pkg}_sinr'], P10[f'real_{pkg}_p']
        mk = (s >= lo) & (s < hi)
        cm = conf(y[mk], p[mk])
        present = np.bincount(y[mk], minlength=len(CLASSES)) > 0
        ax.imshow(np.where(present[:, None], cm, np.nan), cmap=SEQ_BLUE, vmin=0, vmax=1); ax.grid(False)
        for r in np.flatnonzero(~present):          # classes this package does not contain
            ax.add_patch(plt.Rectangle((-0.5, r - 0.5), len(CLASSES), 1, facecolor=GRID, edgecolor='none'))
        for r in np.flatnonzero(present):
            for c in range(len(CLASSES)):
                if cm[r, c] >= 0.01:
                    ax.text(c, r, f'{100 * cm[r, c]:.0f}', ha='center', va='center', fontsize=5.5,
                            color='#ffffff' if cm[r, c] > 0.55 else INK)
        ax.set_xticks(range(len(CLASSES)), LBL, rotation=90, fontsize=7.5)
        ax.set_yticks(range(len(CLASSES)), LBL, fontsize=7.5)
        ax.set(xlabel='predicted', ylabel='true')
        acc = np.mean(p[mk] == y[mk])
        rows10.setdefault(name, {})[f'package {pkg}'] = acc
        ax.set_title(f'Package {pkg}', loc='left', pad=22)
        ax.text(0, 1.012, f'accuracy {acc:.1%} over {mk.sum():,} observations; cell values in %',
                transform=ax.transAxes, fontsize=9, color=INK2, va='bottom')
    fig.suptitle(f'CMAT, all 13 runs: {band_label(lo, hi)}', x=0.01, ha='left', fontweight='semibold', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, f'10{"abc"[j]}_confusion_AB_{name}'); plt.show()
display(pd.DataFrame(rows10).style.format('{:.1%}').set_caption('CMAT accuracy per package and SINR band'))
""")

nbf.write(nb, os.path.join(EXP, 'compare_inh.ipynb'))
print('wrote notebook')
