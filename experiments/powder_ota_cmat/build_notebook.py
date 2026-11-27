"""Generate compare_ota.ipynb: T-PRIME baselines vs CMAT on the POWDER OTA captures, Moran vs USTAR transmitters.

Reads results/results.json, results/preds_*.npz and results/test_meta.npz (eval_ota.py), the POWDER channel
library (/mnt/hdd/CMAT_channels/POWDER) and the training histories.
"""
import os
import nbformat as nbf

EXP = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook()
nb.metadata['kernelspec'] = {'name': 'tprime', 'display_name': 'Python (tprime venv)', 'language': 'python'}  # ~/venvs/tprime
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# T-PRIME baselines vs CMAT on the POWDER OTA captures: Moran vs USTAR

On 2026-10-16 the `wireless_waveforms` lean A packages (modulation, protocol and radar subsets of InH package A)
were sent at 3375 MHz between POWDER rooftop B210s:
* **from Moran** to guesthouse and ustar (3,943 arrays);
* **from USTAR** to moran and ebc (2,290 arrays).

The cut-out arrays are in `/mnt/hdd/waveform_datasets/POWDER_cleaned`. They are at native sample rates, aligned
with their sources, and carry package A's payloads. The two transmitters are compared the way the InH packages A
and B were.

* **Models reused from InH:** the classes, library tastes and synthetic windows are the same as InH, so these are
  evaluated without retraining:
  * the baseline (synthetic + AWGN 0-30 dB), the baseline without AWGN, and random phase only;
  * CMAT with the InH lab channels, which here is a cross-site test.
* **New CMAT models** use the POWDER channel library (`/mnt/hdd/CMAT_channels/POWDER`). It was measured from the
  2026-10-09 OFDM sounding on the same links, because these lean packages have no sounding header.
  * all links;
  * only the Moran-transmitted links;
  * only the USTAR-transmitted links.
* **Low-SNR pair:** a baseline and an all-links CMAT trained with AWGN -10-30 dB, because most POWDER windows are
  below 0 dB.

**Test windows** are 1024 samples at native rate, up to 8 per array, taken where the aligned source holds signal.
Each window gets a SINR from a 9-tap least-squares fit of its source, against the residual. A window with no signal
at all reads about -20 dB with this fit.

**Caveat:** most USTAR slots (2,164 of 2,290) were placed by schedule inference, and the dataset marks their
signal as unverified. Their windows sit at about -20 dB, which is noise. The 126 reference-supported USTAR arrays
are the ones with visible signal.
""")

code("""
import json, os, sys
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

EXP = __EXP__
sys.path.insert(0, EXP)
from ota_common import CHANNELS, CLASSES, GROUP, TXS, INH_EXP
RESULTS_DIR = os.environ.get('OTA_RESULTS', os.path.join(EXP, 'results'))
FIG_DIR = os.path.join(RESULTS_DIR, 'figures'); os.makedirs(FIG_DIR, exist_ok=True)
MODELS = {   # display name -> run name
    'Baseline': 'inh_baseline', 'Baseline, no AWGN': 'inh_noaug', 'Random phase only': 'inh_phase',
    'CMAT, InH channels': 'inh_cmat', 'CMAT, POWDER channels': 'ota_cmat',
    'CMAT, Moran-link channels': 'ota_cmat_moran', 'CMAT, USTAR-link channels': 'ota_cmat_ustar',
    'Baseline, AWGN -10-30': 'ota_lowsnr_baseline', 'CMAT, POWDER channels, AWGN -10-30': 'ota_lowsnr_cmat'}
RES = json.load(open(os.path.join(RESULTS_DIR, 'results.json')))
MODELS = {k: v for k, v in MODELS.items() if v in RES}
PRED = {k: np.load(os.path.join(RESULTS_DIR, f'preds_{v}.npz')) for k, v in MODELS.items()}
META = np.load(os.path.join(RESULTS_DIR, 'test_meta.npz'))
MAIN = [k for k in ('Baseline', 'Baseline, no AWGN', 'Random phase only', 'CMAT, InH channels', 'CMAT, POWDER channels')
        if k in MODELS]
TXNAME = {'moran': 'Moran TX', 'ustar': 'USTAR TX'}
SHORT = {'WiFi-802.11n-HT-Mixed': 'WiFi-11n', 'WiFi-802.11ax-HE-SU': 'WiFi-11ax', 'WiFi-802.11g': 'WiFi-11g',
         'WiFi-802.11b': 'WiFi-11b', 'Zigbee-802.15.4-OQPSK': 'Zigbee', 'Phase-Coded-Binary': 'PhaseCoded-Bin',
         'Polyphase-Coded': 'Polyphase'}
LBL = [SHORT.get(c, c) for c in CLASSES]
""".replace('__EXP__', repr(EXP)))

code("""
# --- style: one hue per model family (blue = no measured channels, aqua = InH channels, orange = POWDER channels);
#     variants within a family differ by hatch / line style. Blue, aqua and orange pass the palette checks for all pairs.
INK, INK2, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
BLUE, AQUA, ORANGE = '#2a78d6', '#1baf7a', '#eb6834'
TXCOL = {'moran': '#6250d6', 'ustar': '#eda100'}   # transmitter identity (violet / yellow), distinct from the model hues
STYLE = {'Baseline': dict(color=BLUE, hatch=None, ls='-', marker='o'),
         'Baseline, no AWGN': dict(color=BLUE, hatch='..', ls=':', marker='v'),
         'Random phase only': dict(color=BLUE, hatch='//', ls='--', marker='s'),
         'CMAT, InH channels': dict(color=AQUA, hatch=None, ls='-', marker='o'),
         'CMAT, POWDER channels': dict(color=ORANGE, hatch=None, ls='-', marker='o'),
         'Baseline, AWGN -10-30': dict(color=BLUE, hatch='xx', ls='-.', marker='D'),
         'CMAT, POWDER channels, AWGN -10-30': dict(color=ORANGE, hatch='xx', ls='-.', marker='D')}
SEQ_BLUE = LinearSegmentedColormap.from_list('seq_blue', ['#f4f8fe', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'text.color': INK, 'axes.titlecolor': INK, 'axes.titlesize': 12, 'axes.titleweight': 'semibold',
    'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'font.size': 10, 'legend.frameon': False, 'lines.linewidth': 2, 'figure.dpi': 110, 'hatch.color': SURFACE,
})
PCT = plt.matplotlib.ticker.PercentFormatter(1.0)

def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name + '.png'), dpi=160, bbox_inches='tight')

def grouped_bars(ax, groups, series, values, fmt='{:.0%}', labels=True):
    n, x = len(series), np.arange(len(groups))
    w = 0.8 / n
    for i, s in enumerate(series):
        st = STYLE[s]
        bars = ax.bar(x + (i - (n - 1) / 2) * w, values[s], w, color=st['color'], hatch=st['hatch'], label=s,
                      edgecolor=SURFACE, linewidth=1.5)
        if labels:
            for b, v in zip(bars, values[s]):
                if not np.isnan(v):
                    ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 2),
                                textcoords='offset points', ha='center', va='bottom', fontsize=7, color=INK2)
    ax.set_xticks(x, groups)

def conf(y, p):
    cm = np.zeros((len(CLASSES), len(CLASSES)))
    np.add.at(cm, (y, p), 1)
    return cm / np.maximum(cm.sum(1, keepdims=True), 1)
""")

md("""
## 1. The test data

Windows per link and their SINR. The SINR fit reads about -20 dB on a window with no signal.
""")
code("""
rows = []
for tx in TXS:
    s, l, q = META[f'{tx}_sinr_db'][::2], META[f'{tx}_link'][::2], META[f'{tx}_presence'][::2]   # one row per window
    for link in np.unique(l):
        m = l == link
        rows.append({'transmitter': TXNAME[tx], 'link': link, 'windows': int(m.sum()),
                     'SINR p10, dB': np.percentile(s[m], 10), 'SINR median, dB': np.median(s[m]),
                     'SINR p90, dB': np.percentile(s[m], 90), 'windows at SINR >= 0 dB': (s[m] >= 0).mean()})
display(pd.DataFrame(rows).set_index(['transmitter', 'link']).style.format(
    {'SINR p10, dB': '{:.1f}', 'SINR median, dB': '{:.1f}', 'SINR p90, dB': '{:.1f}', 'windows at SINR >= 0 dB': '{:.1%}'}))
q, s = META['ustar_presence'][::2], META['ustar_sinr_db'][::2]
display(pd.DataFrame({p: {'windows': int((q == p).sum()), 'SINR median, dB': np.median(s[q == p]),
                          'windows at SINR >= 0 dB': (s[q == p] >= 0).mean()} for p in np.unique(q)}).T
        .style.format({'SINR median, dB': '{:.1f}', 'windows at SINR >= 0 dB': '{:.1%}', 'windows': '{:.0f}'})
        .set_caption('USTAR windows by the dataset presence flag'))
fig, ax = plt.subplots(figsize=(10, 3.6))
e = np.arange(-35, 26, 2.5)
for tx in TXS:
    ax.hist(META[f'{tx}_sinr_db'][::2], bins=e, histtype='step', lw=2, color=TXCOL[tx], label=TXNAME[tx])
ax.axvline(-20.5, color=MUTED, lw=1, ls=':')
ax.annotate('no-signal reading', (-20.5, ax.get_ylim()[1] * 0.55), xytext=(-5, 0), textcoords='offset points',
            ha='right', fontsize=8, color=INK2)
ax.set(title='Window SINR', xlabel='window SINR, dB', ylabel='windows'); ax.legend(loc='upper right')
fig.tight_layout(); save(fig, '1_sinr_hist'); plt.show()
""")

md("""
## 2. The POWDER channel library

Measured on 2026-10-09 from the OFDM sounding captures on the same links (see the library README). The band is
the 10th-90th percentile over a link's estimates; the line is the median.
""")
code("""
idx = pd.read_csv(os.path.join(CHANNELS, 'index.csv'))
f_mhz = np.r_[np.arange(-600, 0), np.arange(1, 601)] * 15e-3
links = sorted(idx.link.unique())
fig, axes = plt.subplots(1, len(links), figsize=(4 * len(links), 3.4), sharey=True)
for ax, link in zip(axes, links):
    g = idx[idx.link == link]
    H = np.stack([sio.loadmat(os.path.join(CHANNELS, 'all', f))['chanEstCurrent'].ravel() for f in g.file])
    db = 20 * np.log10(np.abs(H) + 1e-9)
    col = TXCOL[link.split('->')[0]]
    ax.fill_between(f_mhz, np.percentile(db, 10, 0), np.percentile(db, 90, 0), color=col, alpha=0.2, lw=0)
    ax.plot(f_mhz, np.median(db, 0), color=col, lw=1.2)
    ax.set(title=f'{link}, n={len(g)}', xlabel='MHz', ylim=(-25, 10))
axes[0].set_ylabel('|H|, dB')
fig.tight_layout(); save(fig, '2_channels'); plt.show()
""")

md("## 3. Training curves of the new models")
code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for k in MODELS:
    run = MODELS[k]
    p = os.path.join(EXP, 'checkpoints', run, 'history.json')
    if not os.path.exists(p):
        continue
    h = pd.DataFrame(json.load(open(p)))
    st = STYLE.get(k, dict(color=ORANGE, ls=':'))
    for ax, c in zip(axes, ('val_loss', 'val_acc')):
        ax.plot(h.epoch, h[c], st['ls'], color=st['color'], label=k, lw=1.5)
axes[0].set(title='Validation loss', xlabel='epoch', yscale='log')
axes[1].set(title='Validation accuracy', xlabel='epoch'); axes[1].yaxis.set_major_formatter(PCT)
axes[1].legend(loc='lower right', fontsize=8)
fig.tight_layout(); save(fig, '3_training_curves'); plt.show()
""")

md("""
## 4. Headline: Moran vs USTAR

Accuracy on all windows, then on windows at SINR >= -5 dB and >= 0 dB. Most windows are below 0 dB, so the
thresholded numbers carry the comparison.
""")
code("""
def acc(k, tx, lo=-100):
    y, s, p = META[f'{tx}_label'], META[f'{tx}_sinr_db'], PRED[k][f'real_{tx}_p']
    m = s >= lo
    return np.mean(p[m] == y[m])
groups = [f'{TXNAME[tx]}\\n{lab}' for tx in TXS for lab in ('all', 'SINR \\u2265 -5 dB', 'SINR \\u2265 0 dB')]
vals = {k: [acc(k, tx, lo) for tx in TXS for lo in (-100, -5, 0)] for k in MAIN}
fig, ax = plt.subplots(figsize=(15, 4.4))
grouped_bars(ax, groups, MAIN, vals)
ax.set_ylim(0, 1.08); ax.yaxis.set_major_formatter(PCT); ax.set_ylabel('accuracy')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=len(MAIN), fontsize=8)
ax.set_title('Accuracy by transmitter')
fig.tight_layout(); save(fig, '4_headline'); plt.show()
tbl = pd.DataFrame({k: {f'{TXNAME[tx]}, {lab}': acc(k, tx, lo) for tx in TXS
                        for lab, lo in (('all', -100), ('SINR >= -5 dB', -5), ('SINR >= 0 dB', 0))} for k in MODELS})
display(tbl.style.format('{:.1%}'))
""")

md("""
The two sets do not contain the same classes once a SINR threshold is applied. Above 0 dB, USTAR has only five
classes with at least 30 observations: NB-IoT, Zigbee, OFDM-Generic, Phase-Coded-Binary and Polyphase-Coded,
which are the kinds of tastes the dataset could use as timing references. Moran has 24 classes there, and no WiFi,
5G NR or ATSC windows above 0 dB at all. For a like-for-like comparison, this table gives balanced accuracy (the
mean per-class recall) over the classes both sets contain with at least 30 observations.
""")
code("""
rows = {}
for lo in (-5, 0):
    cnt = {tx: np.bincount(META[f'{tx}_label'][META[f'{tx}_sinr_db'] >= lo], minlength=len(CLASSES)) for tx in TXS}
    shared = [i for i in range(len(CLASSES)) if all(cnt[tx][i] >= 30 for tx in TXS)]
    for k in MODELS:
        for tx in TXS:
            y, s, p = META[f'{tx}_label'], META[f'{tx}_sinr_db'], PRED[k][f'real_{tx}_p']
            rows.setdefault(k, {})[f'{TXNAME[tx]}, SINR >= {lo} dB, {len(shared)} shared classes'] = \
                np.mean([np.mean(p[(s >= lo) & (y == i)] == i) for i in shared])
    print(f'SINR >= {lo} dB shared classes:', ', '.join(CLASSES[i] for i in shared))
display(pd.DataFrame(rows).T.style.format('{:.1%}'))
""")

md("""
## 5. Accuracy vs SINR over the full range

Bins with fewer than 200 observations are not plotted.
""")
code("""
edges = np.array([-35, -20, -15, -10, -5, 0, 5, 10, 25])
names = ['< -20'] + [f'{lo:g} to {hi:g}' for lo, hi in zip(edges[1:-2], edges[2:-1])] + ['\\u2265 10']
xs = np.arange(len(names))
LINE = [k for k in ('Baseline', 'Random phase only', 'CMAT, InH channels', 'CMAT, POWDER channels') if k in MODELS]
fig, axes = plt.subplots(1, 2, figsize=(16, 4.6), sharey=True)
for ax, tx in zip(axes, TXS):
    y, s = META[f'{tx}_label'], META[f'{tx}_sinr_db']
    n = [((s >= lo) & (s < hi)).sum() for lo, hi in zip(edges[:-1], edges[1:])]
    for k in LINE:
        p = PRED[k][f'real_{tx}_p']
        a = [(p == y)[(s >= lo) & (s < hi)].mean() if nn >= 200 else np.nan for (lo, hi), nn in zip(zip(edges[:-1], edges[1:]), n)]
        st = STYLE[k]
        ax.plot(xs, a, ls=st['ls'], marker=st['marker'], color=st['color'], mfc=SURFACE if st['ls'] != '-' else st['color'],
                mec=st['color'], ms=6, mew=1.5, label=k)
    ax.set_xticks(xs, [f'{nm}\\nn={nn:,}' for nm, nn in zip(names, n)], fontsize=7.5)
    ax.set(title=TXNAME[tx], xlabel='window SINR, dB', ylim=(0, 1.02)); ax.yaxis.set_major_formatter(PCT)
axes[0].set_ylabel('accuracy'); axes[0].legend(loc='upper left', fontsize=8)
fig.tight_layout(); save(fig, '5_acc_vs_sinr'); plt.show()
""")

md("""
## 6. Which channels: own transmitter, other transmitter, all, or another site

CMAT accuracy at SINR >= 0 dB, by the channel library used in training. For the Moran windows, the Moran-link
library is the measured channel of the same transmitter, and the USTAR-link library is the other transmitter's.
""")
code("""
cols = [k for k in ('Random phase only', 'CMAT, InH channels', 'CMAT, POWDER channels', 'CMAT, Moran-link channels',
                    'CMAT, USTAR-link channels') if k in MODELS]
own = pd.DataFrame({k: {f'{TXNAME[tx]}, {lab}': acc(k, tx, lo) for tx in TXS for lab, lo in
                        (('SINR >= -5 dB', -5), ('SINR >= 0 dB', 0))} for k in cols})
display(own.style.format('{:.1%}'))
""")

md("""
## 7. Training AWGN range

The low-SNR pair against the same recipes trained with AWGN 0-30 dB.
""")
code("""
PAIR = [k for k in ('Baseline', 'Baseline, AWGN -10-30', 'CMAT, POWDER channels', 'CMAT, POWDER channels, AWGN -10-30')
        if k in MODELS]
fig, axes = plt.subplots(1, 2, figsize=(16, 4.4), sharey=True)
for ax, tx in zip(axes, TXS):
    y, s = META[f'{tx}_label'], META[f'{tx}_sinr_db']
    n = [((s >= lo) & (s < hi)).sum() for lo, hi in zip(edges[:-1], edges[1:])]
    for k in PAIR:
        p = PRED[k][f'real_{tx}_p']
        a = [(p == y)[(s >= lo) & (s < hi)].mean() if nn >= 200 else np.nan for (lo, hi), nn in zip(zip(edges[:-1], edges[1:]), n)]
        st = STYLE[k]
        ax.plot(xs, a, ls=st['ls'], marker=st['marker'], color=st['color'], mfc=st['color'], mec=st['color'], ms=6,
                mew=1.5, label=k)
    ax.set_xticks(xs, [f'{nm}\\nn={nn:,}' for nm, nn in zip(names, n)], fontsize=7.5)
    ax.set(title=TXNAME[tx], xlabel='window SINR, dB', ylim=(0, 1.02)); ax.yaxis.set_major_formatter(PCT)
axes[0].set_ylabel('accuracy'); axes[0].legend(loc='upper left', fontsize=8)
fig.tight_layout(); save(fig, '7_awgn_range'); plt.show()
""")

md("""
## 8. Per link

Accuracy at SINR >= 0 dB on each of the four links.
""")
code("""
lk = [(tx, l) for tx in TXS for l in np.unique(META[f'{tx}_link'])]
def acc_link(k, tx, l, lo=0):
    y, s, p, L = META[f'{tx}_label'], META[f'{tx}_sinr_db'], PRED[k][f'real_{tx}_p'], META[f'{tx}_link']
    m = (L == l) & (s >= lo)
    return np.mean(p[m] == y[m]) if m.sum() >= 100 else np.nan
vals = {k: [acc_link(k, tx, l) for tx, l in lk] for k in MAIN}
fig, ax = plt.subplots(figsize=(13, 4.2))
grouped_bars(ax, [f'{l}\\nn={((META[f"{tx}_link"] == l) & (META[f"{tx}_sinr_db"] >= 0)).sum():,}' for tx, l in lk], MAIN, vals)
ax.set_ylim(0, 1.08); ax.yaxis.set_major_formatter(PCT); ax.set_ylabel('accuracy, SINR \\u2265 0 dB')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=len(MAIN), fontsize=8)
ax.set_title('Accuracy per link')
fig.tight_layout(); save(fig, '8_per_link'); plt.show()
""")

md("""
## 9. Per-class recall, Moran vs USTAR

CMAT with POWDER channels, windows at SINR >= -5 dB. Classes with fewer than 30 observations in a set are left
blank.
""")
code("""
k9 = 'CMAT, POWDER channels' if 'CMAT, POWDER channels' in MODELS else MAIN[-1]
rows = {}
for tx in TXS:
    y, s, p = META[f'{tx}_label'], META[f'{tx}_sinr_db'], PRED[k9][f'real_{tx}_p']
    m = s >= -5
    rows[TXNAME[tx]] = [np.mean(p[m & (y == i)] == i) if (m & (y == i)).sum() >= 30 else np.nan for i in range(len(CLASSES))]
    rows[f'{TXNAME[tx]} n'] = [int((m & (y == i)).sum()) for i in range(len(CLASSES))]
per = pd.DataFrame(rows, index=CLASSES)
per.insert(0, 'group', [GROUP[c] for c in CLASSES])
display(per.style.format({TXNAME[t]: '{:.1%}' for t in TXS}, na_rep='-'))
""")

md("""
## 10. Moran vs USTAR confusions at low, medium and high SINR

These are for CMAT with all POWDER channels. The bands fit this data: -10 to -5 dB, -5 to 0 dB, and 0 dB and
above. Rows are row-normalised, with cell values in % and cells under 1% left blank. A row is greyed out when the
set has no windows of that class in the band. With few USTAR windows above -10 dB, its rows rest on small counts
and cover only a handful of classes (see the note in section 4), so the two panels' accuracies are over different
class mixes.
""")
code("""
BANDS = {'low': (-10, -5), 'medium': (-5, 0), 'high': (0, 100)}
band_label = lambda lo, hi: f'SINR {lo} to {hi} dB' if hi < 100 else f'SINR \\u2265 {lo} dB'
summ = {}
for j, (name, (lo, hi)) in enumerate(BANDS.items()):
    fig, axes = plt.subplots(1, 2, figsize=(21, 10.2))
    for ax, tx in zip(axes, TXS):
        y, s, p = META[f'{tx}_label'], META[f'{tx}_sinr_db'], PRED[k9][f'real_{tx}_p']
        mk = (s >= lo) & (s < hi)
        cm = conf(y[mk], p[mk])
        present = np.bincount(y[mk], minlength=len(CLASSES)) > 0
        ax.imshow(np.where(present[:, None], cm, np.nan), cmap=SEQ_BLUE, vmin=0, vmax=1); ax.grid(False)
        for r in np.flatnonzero(~present):
            ax.add_patch(plt.Rectangle((-0.5, r - 0.5), len(CLASSES), 1, facecolor=GRID, edgecolor='none'))
        for r in np.flatnonzero(present):
            for c in range(len(CLASSES)):
                if cm[r, c] >= 0.01:
                    ax.text(c, r, f'{100 * cm[r, c]:.0f}', ha='center', va='center', fontsize=5.5,
                            color='#ffffff' if cm[r, c] > 0.55 else INK)
        ax.set_xticks(range(len(CLASSES)), LBL, rotation=90, fontsize=7.5)
        ax.set_yticks(range(len(CLASSES)), LBL, fontsize=7.5)
        ax.set(xlabel='predicted', ylabel='true')
        a = np.mean(p[mk] == y[mk]) if mk.any() else np.nan
        summ.setdefault(name, {})[TXNAME[tx]] = a
        ax.set_title(TXNAME[tx], loc='left', pad=22)
        ax.text(0, 1.012, f'accuracy {a:.1%} over {mk.sum():,} observations; cell values in %',
                transform=ax.transAxes, fontsize=9, color=INK2, va='bottom')
    fig.suptitle(f'{k9}: {band_label(lo, hi)}', x=0.01, ha='left', fontweight='semibold', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, f'10{"abc"[j]}_confusion_moran_ustar_{name}'); plt.show()
display(pd.DataFrame(summ).style.format('{:.1%}').set_caption(f'{k9} accuracy per transmitter and SINR band'))
""")

md("""
## 11. Example signals in each SINR band

These are example windows from the three SINR bands of the confusion matrices, Moran above and USTAR below. They
use the four classes that have windows in every band in both sets: Zigbee, OFDM-Generic, Phase-Coded-Binary and
Polyphase-Coded. Each example is the window whose SINR is closest to the median SINR of that class in the band.

Each panel is a spectrum (Welch, 128-sample segments).

* **Received** (coloured): the 1024-sample window cut from the capture, exactly as the classifier gets it before
  RMS normalisation.
* **Ground truth** (grey, a visual aid only): what the transmitted waveform contributes to the received window.
  * **How it is computed:** the window is aligned sample-for-sample with its source array. The source is shifted by
    -4..+4 samples, and the received window is fitted as a weighted sum of those 9 copies by least squares. The
    fitted sum is the ground-truth line.
  * **What it absorbs:** the channel's gain, phase, small delay and frequency selectivity. Noise, interference and
    distortion stay in the residual, which is the gap between the two lines.
  * **SINR:** the window's SINR is the ground truth's power over the residual's power. Nine free taps also capture
    a little of the noise (about 9/1024 of it), so on a window with no signal the SINR reads about -20 dB.
  * **Visual aid only:** the fit needs the transmitted waveform. It is an analysis tool, and the classifier never
    sees it.

Each title gives the transmitter, the window's SINR, the true class, and the class CMAT with POWDER channels
assigned to the window with its confidence, marked ✓ if right and ✗ if wrong. The classifier makes two
observations per window; the window's class is the one with the highest probability averaged over both, and the
confidence is that average probability.
""")
code("""
from scipy.signal import welch
from ota_common import metadata, load_source
SRC = metadata().set_index('file').source_waveform
EX_CLASSES = ['Zigbee-802.15.4-OQPSK', 'OFDM-Generic', 'Phase-Coded-Binary', 'Polyphase-Coded']
REAL = {tx: dict(np.load(os.path.join(EXP, 'data/OTA_REAL', f'{tx}.npz'))) for tx in TXS}   # load each array once
P11 = {tx: np.load(os.path.join(RESULTS_DIR, 'preds_ota_cmat.npz'))[f'real_{tx}_prob'] for tx in TXS}   # probabilities
GROUND_TRUTH = '#8a8984'

def signal_part(z, i):
    # the aligned source through the least-squares 9-tap FIR, as in make_real_set.py
    s, fs = load_source(SRC[z['fname'][i]])
    p, w = int(z['start'][i]), z['x'][i].astype(complex)
    se = s[(p - 4 + np.arange(1024 + 8)) % len(s)]
    A = np.stack([se[8 - k:8 - k + 1024] for k in range(9)], 1)
    h, *_ = np.linalg.lstsq(A, w, rcond=None)
    return w, A @ h, fs

def psd_db(x, fs):
    f, p = welch(x, fs=fs, nperseg=128, return_onesided=False, scaling='density')
    o = np.argsort(f)
    return f[o] / 1e6, 10 * np.log10(p[o] + 1e-20)

for j, (name, (lo, hi)) in enumerate(BANDS.items()):
    fig = plt.figure(figsize=(19, 9.5))
    gs = fig.add_gridspec(2, len(EX_CLASSES), hspace=0.62, wspace=0.3)
    for r, tx in enumerate(TXS):
        z = REAL[tx]
        for c, cls in enumerate(EX_CLASSES):
            ax_f = fig.add_subplot(gs[r, c])
            cand = np.flatnonzero((z['label'] == CLASSES.index(cls)) & (z['sinr_db'] >= lo) & (z['sinr_db'] < hi))
            if len(cand) == 0:
                ax_f.text(0.5, 0.5, 'no window in this band', ha='center', va='center', transform=ax_f.transAxes,
                          color=MUTED)
                ax_f.set_axis_off()
                continue
            i = cand[np.argmin(np.abs(z['sinr_db'][cand] - np.median(z['sinr_db'][cand])))]
            w, gt, fs = signal_part(z, i)
            # ground truth underneath as the reference, the received window on top
            for x, col, lw, lab in ((gt, GROUND_TRUTH, 1.6, 'ground truth (visual aid only)'), (w, TXCOL[tx], 1.2, 'received')):
                f, pdb = psd_db(x, fs)
                ax_f.plot(f, pdb, color=col, lw=lw, label=lab)
            prob = P11[tx][2 * i:2 * i + 2].astype(float).mean(0)   # the window's two observations
            k = int(prob.argmax())
            mark = '\\u2713' if k == CLASSES.index(cls) else '\\u2717'
            ax_f.set_title(f'{TXNAME[tx]} \\u00b7 SINR {z["sinr_db"][i]:.1f} dB\\n'
                           f'true {SHORT.get(cls, cls)}\\n'
                           f'classified {SHORT.get(CLASSES[k], CLASSES[k])} {prob[k]:.0%} {mark}', fontsize=9)
            ax_f.set_xlabel(f'MHz, fs {fs / 1e6:g} MS/s', fontsize=8)
            ax_f.tick_params(labelsize=7.5)
            if c == 0:
                ax_f.set_ylabel('PSD, dB', fontsize=8.5)
    fig.suptitle(f'Example windows: {band_label(lo, hi)}', x=0.01, ha='left', fontweight='semibold', fontsize=13)
    key = [plt.Line2D([], [], color=TXCOL[t], lw=1.2, label=f'received, {TXNAME[t]}') for t in TXS] + \
          [plt.Line2D([], [], color=GROUND_TRUTH, lw=1.6, label='ground truth (visual aid only)')]
    fig.legend(handles=key, loc='upper right', ncol=3, fontsize=9, bbox_to_anchor=(0.99, 0.995))
    fig.subplots_adjust(top=0.88, bottom=0.07); save(fig, f'11{"abc"[j]}_examples_{name}'); plt.show()
""")

nbf.write(nb, os.path.join(EXP, 'compare_ota.ipynb'))
print('wrote notebook')
