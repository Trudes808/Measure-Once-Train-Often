"""Generate compare_1023.ipynb: T-PRIME baselines vs CMAT on the POWDER 2026-10-23 captures, per link.

Reads results/results.json, results/preds_*.npz and results/test_meta.npz (eval_1023.py), the 2026-10-23 and
2026-10-09 POWDER channel libraries, the 2026-10-16 test sets and results (experiments/powder_ota_cmat) and the
training histories.
"""
import os
import nbformat as nbf

EXP = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook()
nb.metadata['kernelspec'] = {'name': 'tprime', 'display_name': 'Python (tprime venv)', 'language': 'python'}  # ~/venvs/tprime
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# T-PRIME baselines vs CMAT on the POWDER 2026-10-23 captures

On 2026-10-23 the `wireless_waveforms` packages were sent at 3383 MHz over three POWDER links:
* **Moran B210 -> USTAR rooftop X310:** the full package A in 11 chunks (1,192 arrays, 32 classes, several copies
  per array). The rooftop USTAR X310 is a different node from the USTAR B210 of the earlier campaigns.
* **EBC B210 -> Guesthouse B210** and **Guesthouse B210 -> EBC B210:** lean A, the modulation, protocol and radar
  subsets of package A (1,399 and 1,342 arrays, 32 classes, one copy per array).

The cut-out arrays are in `/mnt/hdd/wireless_waveforms/POWDER_cleaned_1023`. They are at native sample rates,
aligned with their sources, and carry package A's payloads. The three links are compared the way the InH packages A
and B and the 2026-10-16 Moran and USTAR sets were.

Unlike the 2026-10-16 lean packages, this campaign recorded OFDM sounding on all three links: 3 captures of 15
frames each. That gives a channel library measured on the same day and links as the test data,
`/mnt/hdd/CMAT_channels/POWDER_1023` (135 estimates, README inside).

* **Models reused without retraining:**
  * from InH: the baseline (synthetic + AWGN 0-30 dB), the baseline without AWGN, random phase only, and CMAT with
    the InH lab channels;
  * from the 2026-10-16 experiment: CMAT with the 2026-10-09 POWDER channels (other links), its Moran-link and
    USTAR-link variants, and the low-SNR pair trained with AWGN -10-30 dB.
* **New CMAT models**, all with AWGN 0-30 dB:
  * the 2026-10-23 channels of all three links;
  * only the X310 link's channels, so the B210 links are unseen;
  * only the B210 links' channels, so the X310 link is unseen;
  * the 2026-10-09 and 2026-10-23 libraries together;
  * the 2026-10-23 channels, each with 8 random common phases.

**Test windows** are 1024 samples at native rate, up to 8 per array, taken where the aligned source holds signal.
Each window gets a SINR from a 9-tap least-squares fit of its source, against the residual.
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
from p1023_common import CHANNELS, CHANNELS_1009, CLASSES, GROUP, SETS, LINK_NAME, OTA_1016, OTA_EXP
RESULTS_DIR = os.environ.get('P1023_RESULTS', os.path.join(EXP, 'results'))
FIG_DIR = os.path.join(RESULTS_DIR, 'figures'); os.makedirs(FIG_DIR, exist_ok=True)
MODELS = {   # display name -> run name
    'Baseline': 'inh_baseline', 'Baseline, no AWGN': 'inh_noaug', 'Random phase only': 'inh_phase',
    'CMAT, InH channels': 'inh_cmat', 'CMAT, 10-09 channels': 'ota_cmat',
    'CMAT, 10-09 Moran-link channels': 'ota_cmat_moran', 'CMAT, 10-09 USTAR-link channels': 'ota_cmat_ustar',
    'Baseline, AWGN -10-30': 'ota_lowsnr_baseline', 'CMAT, 10-09 channels, AWGN -10-30': 'ota_lowsnr_cmat',
    'CMAT, 10-23 channels': 'p1023_cmat', 'CMAT, 10-23 X310-link channels': 'p1023_cmat_x310',
    'CMAT, 10-23 B210-link channels': 'p1023_cmat_b210', 'CMAT, 10-09 + 10-23 channels': 'p1023_cmat_both',
    'CMAT, 10-23 channels, random phase': 'p1023_cmat_rphase'}
RES = json.load(open(os.path.join(RESULTS_DIR, 'results.json')))
MODELS = {k: v for k, v in MODELS.items() if v in RES}
PRED = {k: np.load(os.path.join(RESULTS_DIR, f'preds_{v}.npz')) for k, v in MODELS.items()}
META = np.load(os.path.join(RESULTS_DIR, 'test_meta.npz'))
MAIN = [k for k in ('Baseline', 'Baseline, no AWGN', 'Random phase only', 'CMAT, InH channels', 'CMAT, 10-09 channels',
                    'CMAT, 10-23 channels') if k in MODELS]
BEST = 'CMAT, 10-23 channels' if 'CMAT, 10-23 channels' in MODELS else MAIN[-1]   # model of sections 7-9
TAGS = list(SETS.values())                                   # x310, ebc_gh, gh_ebc
SETNAME = {t: LINK_NAME[l] for l, t in SETS.items()}
SHORT = {'WiFi-802.11n-HT-Mixed': 'WiFi-11n', 'WiFi-802.11ax-HE-SU': 'WiFi-11ax', 'WiFi-802.11g': 'WiFi-11g',
         'WiFi-802.11b': 'WiFi-11b', 'Zigbee-802.15.4-OQPSK': 'Zigbee', 'Phase-Coded-Binary': 'PhaseCoded-Bin',
         'Polyphase-Coded': 'Polyphase'}
LBL = [SHORT.get(c, c) for c in CLASSES]
""".replace('__EXP__', repr(EXP)))

code("""
# --- style: one hue per model family, as in the InH and 2026-10-16 notebooks (blue = no measured channels,
#     aqua = InH channels, orange = POWDER channels); variants within a family differ by hatch / line style.
#     Blue, orange and aqua pass the palette checks for all pairs. Links have their own hues (violet, magenta,
#     green; also all-pairs valid), used only in figures without model colours.
INK, INK2, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
BLUE, AQUA, ORANGE = '#2a78d6', '#1baf7a', '#eb6834'
LINKCOL = {'x310': '#6250d6', 'ebc_gh': '#e87ba4', 'gh_ebc': '#008300'}
STYLE = {'Baseline': dict(color=BLUE, hatch=None, ls='-', marker='o'),
         'Baseline, no AWGN': dict(color=BLUE, hatch='..', ls=':', marker='v'),
         'Random phase only': dict(color=BLUE, hatch='//', ls='--', marker='s'),
         'CMAT, InH channels': dict(color=AQUA, hatch=None, ls='-', marker='o'),
         'CMAT, 10-09 channels': dict(color=ORANGE, hatch='\\\\\\\\', ls='--', marker='s'),
         'CMAT, 10-23 channels': dict(color=ORANGE, hatch=None, ls='-', marker='o'),
         'CMAT, 10-23 X310-link channels': dict(color=ORANGE, hatch='xx', ls=':', marker='^'),
         'CMAT, 10-23 B210-link channels': dict(color=ORANGE, hatch='++', ls='-.', marker='v'),
         'CMAT, 10-09 + 10-23 channels': dict(color=ORANGE, hatch='..', ls=(0, (5, 1, 1, 1)), marker='D'),
         'CMAT, 10-23 channels, random phase': dict(color=ORANGE, hatch='oo', ls=(0, (1, 1)), marker='P')}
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

def acc(k, tag, lo=-100, hi=1000):
    y, s, p = META[f'{tag}_label'], META[f'{tag}_sinr_db'], PRED[k][f'real_{tag}_p']
    m = (s >= lo) & (s < hi)
    return np.mean(p[m] == y[m]) if m.any() else np.nan
""")

md("""
## 1. The test data, and how it compares with 2026-10-16

Windows per link and their SINR. The grey lines are the 2026-10-16 Moran and USTAR test sets, built with the
same window rule and SINR fit; there, a window with no signal reads about -20 dB.
""")
code("""
rows = []
for tag in TAGS:
    s, y = META[f'{tag}_sinr_db'][::2], META[f'{tag}_label'][::2]   # one row per window
    rows.append({'set': SETNAME[tag], 'windows': len(s), 'classes': len(np.unique(y)),
                 'SINR p10, dB': np.percentile(s, 10), 'SINR median, dB': np.median(s), 'SINR p90, dB': np.percentile(s, 90),
                 'windows at SINR >= 0 dB': (s >= 0).mean(), 'windows at SINR >= 10 dB': (s >= 10).mean()})
OLD = {tx: np.load(os.path.join(OTA_1016, f'{tx}.npz'))['sinr_db'] for tx in ('moran', 'ustar')}
OLDNAME = {'moran': '2026-10-16 Moran TX', 'ustar': '2026-10-16 USTAR TX'}
for tx, s in OLD.items():
    rows.append({'set': OLDNAME[tx], 'windows': len(s), 'classes': np.nan,
                 'SINR p10, dB': np.percentile(s, 10), 'SINR median, dB': np.median(s), 'SINR p90, dB': np.percentile(s, 90),
                 'windows at SINR >= 0 dB': (s >= 0).mean(), 'windows at SINR >= 10 dB': (s >= 10).mean()})
display(pd.DataFrame(rows).set_index('set').style.format(
    {'windows': '{:,.0f}', 'classes': '{:.0f}', 'SINR p10, dB': '{:.1f}', 'SINR median, dB': '{:.1f}',
     'SINR p90, dB': '{:.1f}', 'windows at SINR >= 0 dB': '{:.1%}', 'windows at SINR >= 10 dB': '{:.1%}'}, na_rep='-'))
fig, ax = plt.subplots(figsize=(11, 3.8))
e = np.arange(-35, 45.1, 2.5)
for tx, ls in (('moran', '--'), ('ustar', ':')):
    ax.hist(OLD[tx], bins=e, histtype='step', lw=1.5, ls=ls, color=MUTED, label=OLDNAME[tx], density=True)
for tag in TAGS:
    ax.hist(META[f'{tag}_sinr_db'][::2], bins=e, histtype='step', lw=2, color=LINKCOL[tag], label=SETNAME[tag], density=True)
ax.set(title='Window SINR', xlabel='window SINR, dB', ylabel='share of windows per dB'); ax.legend(loc='upper left', fontsize=8.5)
fig.tight_layout(); save(fig, '1_sinr_hist'); plt.show()
""")

md("""
## 2. The 2026-10-23 channel library

Measured from the sounding captures of each link (see the library README). The coloured band is the 10th-90th
percentile over a link's 45 estimates, and the line is the median. The grey band is the same percentile range over
all 126 estimates of the 2026-10-09 library, the one the earlier POWDER CMAT models were trained with.
""")
code("""
idx = pd.read_csv(os.path.join(CHANNELS, 'index.csv'))
idx09 = pd.read_csv(os.path.join(CHANNELS_1009, 'index.csv'))
f_mhz = np.r_[np.arange(-600, 0), np.arange(1, 601)] * 15e-3
load_db = lambda d, files: 20 * np.log10(np.abs(np.stack([sio.loadmat(os.path.join(d, 'all', f))['chanEstCurrent'].ravel()
                                                          for f in files])) + 1e-9)
db09 = load_db(CHANNELS_1009, idx09.file)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
for ax, (link, tag) in zip(axes, SETS.items()):
    g = idx[idx.link == link]
    db = load_db(CHANNELS, g.file)
    ax.fill_between(f_mhz, np.percentile(db09, 10, 0), np.percentile(db09, 90, 0), color=MUTED, alpha=0.25, lw=0,
                    label='2026-10-09 library, all links')
    ax.fill_between(f_mhz, np.percentile(db, 10, 0), np.percentile(db, 90, 0), color=LINKCOL[tag], alpha=0.25, lw=0)
    ax.plot(f_mhz, np.median(db, 0), color=LINKCOL[tag], lw=1.4, label=f'{SETNAME[tag]}, n={len(g)}')
    ax.set(title=SETNAME[tag], xlabel='MHz', ylim=(-25, 10)); ax.legend(loc='lower center', fontsize=8)
axes[0].set_ylabel('|H|, dB')
fig.tight_layout(); save(fig, '2_channels'); plt.show()
inh = pd.read_csv('/mnt/hdd/CMAT_channels/InH/index.csv'); inh = inh[inh.used]
summ = pd.concat([
    idx.assign(library='POWDER 2026-10-23').groupby(['library', 'link']).agg(
        estimates=('file', 'size'), est_snr=('snr_db', 'median'), rms=('rms_delay_ns', 'median'), std=('std_absH_db', 'median'),
        phases=('capture', 'nunique')),
    idx09.assign(library='POWDER 2026-10-09').groupby(['library', 'link']).agg(
        estimates=('file', 'size'), est_snr=('snr_db', 'median'), rms=('rms_delay_ns', 'median'), std=('std_absH_db', 'median')),
    inh.assign(library='InH lab', link='all 13 runs').groupby(['library', 'link']).agg(
        estimates=('file', 'size'), est_snr=('snr_db', 'median'), rms=('rms_delay_ns', 'median'), std=('std_absH_db', 'median'))])
summ.columns = ['estimates', 'estimate SNR, dB', 'RMS delay spread, ns', 'std of |H|, dB', 'captures']
display(summ.style.format({'estimates': '{:.0f}', 'estimate SNR, dB': '{:.1f}', 'RMS delay spread, ns': '{:.0f}',
                           'std of |H|, dB': '{:.1f}', 'captures': '{:.0f}'}, na_rep='-')
        .set_caption('Medians per link. The 2026-10-23 estimates hold one common phase per capture.'))
""")

md("""
Each 2026-10-23 sounding capture has a single common phase across its 15 frames, because the frames are
CFO-corrected without phase tracking. So the plain 10-23 library spans only 9 phases, one per capture. The
random-phase variant copies every estimate with 8 uniform random phases, which separates the measured channel shape
from phase diversity.
""")

md("## 3. Training curves of the new models")
code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for k, run in MODELS.items():
    p = os.path.join(EXP, 'checkpoints', run, 'history.json')
    if not run.startswith('p1023') or not os.path.exists(p):
        continue
    h = pd.DataFrame(json.load(open(p)))
    st = STYLE[k]
    for ax, c in zip(axes, ('val_loss', 'val_acc')):
        ax.plot(h.epoch, h[c], ls=st['ls'], color=st['color'], label=k, lw=1.5)
axes[0].set(title='Validation loss', xlabel='epoch', yscale='log')
axes[1].set(title='Validation accuracy', xlabel='epoch'); axes[1].yaxis.set_major_formatter(PCT)
axes[1].legend(loc='lower right', fontsize=8)
fig.tight_layout(); save(fig, '3_training_curves'); plt.show()
""")

md("""
## 4. Headline: accuracy per link

Accuracy on all windows and on windows at SINR >= 10 dB, the same threshold as the InH package-A confusions.
""")
code("""
groups = [f'{SETNAME[t]}\\n{lab}' for t in TAGS for lab in ('all', 'SINR \\u2265 10 dB')]
vals = {k: [acc(k, t, lo) for t in TAGS for lo in (-100, 10)] for k in MAIN}
fig, ax = plt.subplots(figsize=(15, 4.4))
grouped_bars(ax, groups, MAIN, vals)
ax.set_ylim(0, 1.08); ax.yaxis.set_major_formatter(PCT); ax.set_ylabel('accuracy')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=len(MAIN), fontsize=8)
ax.set_title('Accuracy by link')
fig.tight_layout(); save(fig, '4_headline'); plt.show()
tbl = pd.DataFrame({k: {**{f'{SETNAME[t]}, {lab}': acc(k, t, lo) for t in TAGS for lab, lo in (('all', -100), ('SINR >= 10 dB', 10))},
                        'synthetic val, through 10-23 channels': RES[MODELS[k]]['val_cmat_1023']['acc'],
                        'synthetic val, AWGN': RES[MODELS[k]]['val_awgn']['acc']} for k in MODELS}).T
display(tbl.style.format('{:.1%}'))
""")

md("""
The same models on the 2026-10-16 sets (from `../powder_ota_cmat/results/results.json`), next to the
2026-10-23 links. The 2026-10-16 USTAR set is mostly schedule-inferred slots with no visible signal.
""")
code("""
OLDRES = json.load(open(os.path.join(OTA_EXP, 'results', 'results.json')))
cmp = {}
for k, run in MODELS.items():
    if run not in OLDRES:
        continue
    r = OLDRES[run]
    cmp[k] = {'10-16 Moran TX, all': r['real_moran']['all']['acc'], '10-16 Moran TX, SINR >= 0 dB': r['real_moran']['sinr_ge_0dB']['acc'],
              '10-16 USTAR TX, SINR >= 0 dB': r['real_ustar']['sinr_ge_0dB']['acc'],
              **{f'10-23 {SETNAME[t]}, all': acc(k, t) for t in TAGS}}
display(pd.DataFrame(cmp).T.style.format('{:.1%}'))
""")

md("""
## 5. Accuracy vs SINR

Bins with fewer than 200 observations are not plotted. Windows above 25 dB (6% of the X310 link's, under 1% of the
B210 links') are left out of the plot; they are in the section 4 totals.
""")
code("""
edges = np.arange(-10, 25.1, 5)
names = [f'{lo:g} to {hi:g}' for lo, hi in zip(edges[:-1], edges[1:])]
xs = np.arange(len(names))
LINE = [k for k in ('Baseline', 'Random phase only', 'CMAT, InH channels', 'CMAT, 10-09 channels', 'CMAT, 10-23 channels')
        if k in MODELS]
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6), sharey=True)
for ax, t in zip(axes, TAGS):
    s = META[f'{t}_sinr_db']
    n = [((s >= lo) & (s < hi)).sum() for lo, hi in zip(edges[:-1], edges[1:])]
    for k in LINE:
        a = [acc(k, t, lo, hi) if nn >= 200 else np.nan for lo, hi, nn in zip(edges[:-1], edges[1:], n)]
        st = STYLE[k]
        ax.plot(xs, a, ls=st['ls'], marker=st['marker'], color=st['color'], mfc=SURFACE if st['ls'] != '-' else st['color'],
                mec=st['color'], ms=6, mew=1.5, label=k)
    ax.set_xticks(xs, [f'{nm}\\nn={nn:,}' for nm, nn in zip(names, n)], fontsize=7.5)
    ax.set(title=SETNAME[t], xlabel='window SINR, dB', ylim=(0, 1.02)); ax.yaxis.set_major_formatter(PCT)
axes[0].set_ylabel('accuracy'); axes[0].legend(loc='lower right', fontsize=8)
fig.tight_layout(); save(fig, '5_acc_vs_sinr'); plt.show()
""")

md("""
## 6. Which channels

CMAT accuracy by the channel library used in training. The X310-link library has never seen the two B210 links,
and the B210-link library has never seen the X310 link; those cells are the held-out-link test. Darker is higher.
""")
code("""
cols = [k for k in ('Random phase only', 'CMAT, InH channels', 'CMAT, 10-09 channels', 'CMAT, 10-23 channels',
                    'CMAT, 10-23 X310-link channels', 'CMAT, 10-23 B210-link channels', 'CMAT, 10-09 + 10-23 channels',
                    'CMAT, 10-23 channels, random phase') if k in MODELS]
seen = {'CMAT, 10-23 X310-link channels': {'x310'}, 'CMAT, 10-23 B210-link channels': {'ebc_gh', 'gh_ebc'}}
ch = pd.DataFrame({k: {f'{SETNAME[t]}, {lab}': acc(k, t, lo) for t in TAGS for lab, lo in (('all', -100), ('SINR >= 10 dB', 10))}
                   for k in cols}).T
held = pd.DataFrame('', index=ch.index, columns=ch.columns)
for k, own in seen.items():
    if k in held.index:
        for t in TAGS:
            if t not in own:
                held.loc[k, [c for c in ch.columns if c.startswith(SETNAME[t])]] = 'font-style: italic; text-decoration: underline'
display(ch.style.format('{:.1%}').background_gradient(cmap=SEQ_BLUE, axis=None, vmin=0.6, vmax=1.0)
        .apply(lambda _: held, axis=None).set_caption('Underlined italic: link not in the training library'))
""")

md("""
The X310-link-only model is the outlier, and the reason is phase coverage rather than the link. Its library is 3
captures whose common phases are 119°, 110° and -52°, so it trains on effectively two phases. It reaches 96% on
validation through those same channels, but only 62% on clean synthetic windows (phase 0) and 70-76% on every real
link, including its own. The real windows arrive at a uniformly random phase. The figure shows the channel phase of
300 test windows per link (the phase of the 9-tap fit's summed taps) against the capture phases of each library.
The B210-link library has 6 capture phases spread around the circle and does much better, including on the X310 link
it has never seen.
""")
code("""
from p1023_common import metadata, load_source
SRC = metadata().set_index('file').source_waveform
REAL = {t: dict(np.load(os.path.join(EXP, 'data/REAL', f'{t}.npz'))) for t in TAGS}   # also used in section 9

def fit_phase(z, i):
    s, fs = load_source(SRC[z['fname'][i]])
    p, w = int(z['start'][i]), z['x'][i].astype(complex)
    se = s[(p - 4 + np.arange(1024 + 8)) % len(s)]
    h, *_ = np.linalg.lstsq(np.stack([se[8 - k:8 - k + 1024] for k in range(9)], 1), w, rcond=None)
    return np.degrees(np.angle(h.sum()))

rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(11, 3.6))
for t in TAGS:
    ph = [fit_phase(REAL[t], i) for i in rng.choice(len(REAL[t]['x']), 300, replace=False)]
    ax.hist(ph, bins=np.arange(-180, 181, 30), histtype='step', lw=2, color=LINKCOL[t], label=f'test windows, {SETNAME[t]}')
cap = idx.groupby(['link', 'capture']).phase_deg.median().reset_index()
for (link, tag), yv in zip(SETS.items(), (44, 47, 50)):
    c = cap[cap.link == link]
    ax.scatter(c.phase_deg, np.full(len(c), yv), marker='v', s=70, color=LINKCOL[tag], edgecolor=SURFACE, lw=1.5, zorder=3,
               label=f'capture phases, {SETNAME[tag]}')
ax.set(title='Channel phase: test windows vs the 10-23 library', xlabel='phase, degrees', ylabel='windows per 30\\u00b0',
       xlim=(-180, 180), ylim=(0, 54)); ax.set_xticks(range(-180, 181, 60))
ax.legend(loc='center left', fontsize=8, bbox_to_anchor=(1.01, 0.5))
fig.tight_layout(); save(fig, '6_phase_coverage'); plt.show()
print('X310-link-only model, synthetic validation: clean', f"{RES['p1023_cmat_x310']['val_clean']['acc']:.1%},",
      'through its own channels', f"{json.load(open(os.path.join(EXP, 'checkpoints/p1023_cmat_x310/history.json')))[-1]['val_acc']:.1%}")
""")

md("""
## 7. X310 link vs B210 links: per-class recall

The model is CMAT with the 2026-10-23 channels, on all windows. Classes with fewer than 30 observations in a set are
left blank. The X310 link carries the full package A and the B210 links lean A, which has the same classes but fewer
tastes and one copy per array.
""")
code("""
rows = {}
for t in TAGS:
    y, p = META[f'{t}_label'], PRED[BEST][f'real_{t}_p']
    rows[SETNAME[t]] = [np.mean(p[y == i] == i) if (y == i).sum() >= 30 else np.nan for i in range(len(CLASSES))]
    rows[f'{SETNAME[t]} n'] = [int((y == i).sum()) for i in range(len(CLASSES))]
    rows[f'{SETNAME[t]} SINR'] = [np.median(META[f'{t}_sinr_db'][y == i]) if (y == i).any() else np.nan for i in range(len(CLASSES))]
per = pd.DataFrame(rows, index=CLASSES)
per.insert(0, 'group', [GROUP[c] for c in CLASSES])
fmt = {**{SETNAME[t]: '{:.1%}' for t in TAGS}, **{f'{SETNAME[t]} SINR': '{:.1f}' for t in TAGS}}
display(per.style.format(fmt, na_rep='-').set_caption(f'{BEST}: recall, observations and median window SINR (dB) per class'))
""")

md("""
## 8. Confusions per link at low, medium and high SINR

The model is CMAT with the 2026-10-23 channels. The bands fit this data: below 10 dB, 10 to 15 dB, and 15 dB and
above. Rows are row-normalised, with cell values in % and cells under 1% left blank. A row is greyed out when the set
has no windows of that class in the band, so the panels' accuracies are over different class mixes.
""")
code("""
BANDS = {'low': (-100, 10), 'medium': (10, 15), 'high': (15, 100)}
band_label = lambda lo, hi: f'SINR < {hi} dB' if lo <= -100 else (f'SINR {lo} to {hi} dB' if hi < 100 else f'SINR \\u2265 {lo} dB')
summ = {}
for j, (name, (lo, hi)) in enumerate(BANDS.items()):
    fig, axes = plt.subplots(1, 3, figsize=(31, 10.6))
    for ax, t in zip(axes, TAGS):
        y, s, p = META[f'{t}_label'], META[f'{t}_sinr_db'], PRED[BEST][f'real_{t}_p']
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
        summ.setdefault(name, {})[SETNAME[t]] = a
        ax.set_title(SETNAME[t], loc='left', pad=22)
        ax.text(0, 1.012, f'accuracy {a:.1%} over {mk.sum():,} observations; cell values in %',
                transform=ax.transAxes, fontsize=9, color=INK2, va='bottom')
    fig.suptitle(f'{BEST}: {band_label(lo, hi)}', x=0.01, ha='left', fontweight='semibold', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, f'8{"abc"[j]}_confusion_links_{name}'); plt.show()
display(pd.DataFrame(summ).style.format('{:.1%}').set_caption(f'{BEST} accuracy per link and SINR band'))
""")

md("""
## 9. Example signals in each SINR band

These are example windows from the three SINR bands of the confusion matrices, one row per link. They use LTE-DL,
OFDM-Generic, FHFM-Generic and LFM-Single, the classes with windows in (nearly) every band on every link. Each example
is the window whose SINR is closest to the median SINR of that class in the band.

Each panel is a spectrum (Welch, 128-sample segments).

* **Received** (coloured): the 1024-sample window cut from the capture, exactly as the classifier gets it before
  RMS normalisation.
* **Ground truth** (grey, a visual aid only): what the transmitted waveform contributes to the received window. The
  source is shifted by -4..+4 samples, and the received window is fitted as a weighted sum of those 9 copies by least
  squares. The fit absorbs the channel's gain, phase, small delay and frequency selectivity; noise, interference and
  distortion stay in the residual, the gap between the two lines. The window's SINR is the ground truth's power over
  the residual's power. The classifier never sees the ground truth.

Each title gives the link, the window's SINR, the true class, and the class CMAT with the 2026-10-23 channels
assigned with its confidence (the probability averaged over the window's two observations), marked ✓ if right and
✗ if wrong.
""")
code("""
from scipy.signal import welch
EX_CLASSES = ['LTE-DL', 'OFDM-Generic', 'FHFM-Generic', 'LFM-Single']
PROB = {t: np.load(os.path.join(RESULTS_DIR, f'preds_{MODELS[BEST]}.npz'))[f'real_{t}_prob'] for t in TAGS}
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
    fig = plt.figure(figsize=(19, 12.5))
    gs = fig.add_gridspec(3, len(EX_CLASSES), hspace=0.6, wspace=0.3)
    for r, t in enumerate(TAGS):
        z = REAL[t]
        for c, cls in enumerate(EX_CLASSES):
            ax = fig.add_subplot(gs[r, c])
            cand = np.flatnonzero((z['label'] == CLASSES.index(cls)) & (z['sinr_db'] >= lo) & (z['sinr_db'] < hi))
            if len(cand) == 0:
                ax.text(0.5, 0.5, f'{SETNAME[t]}\\nno {SHORT.get(cls, cls)} window in this band', ha='center', va='center',
                        transform=ax.transAxes, color=MUTED)
                ax.set_axis_off()
                continue
            i = cand[np.argmin(np.abs(z['sinr_db'][cand] - np.median(z['sinr_db'][cand])))]
            w, gt, fs = signal_part(z, i)
            # ground truth underneath as the reference, the received window on top
            for x, col, lw in ((gt, GROUND_TRUTH, 1.6), (w, LINKCOL[t], 1.2)):
                f, pdb = psd_db(x, fs)
                ax.plot(f, pdb, color=col, lw=lw)
            prob = PROB[t][2 * i:2 * i + 2].astype(float).mean(0)   # the window's two observations
            k = int(prob.argmax())
            mark = '\\u2713' if k == CLASSES.index(cls) else '\\u2717'
            ax.set_title(f'{SETNAME[t]} \\u00b7 SINR {z["sinr_db"][i]:.1f} dB\\n'
                         f'true {SHORT.get(cls, cls)}\\n'
                         f'classified {SHORT.get(CLASSES[k], CLASSES[k])} {prob[k]:.0%} {mark}', fontsize=9)
            ax.set_xlabel(f'MHz, fs {fs / 1e6:g} MS/s', fontsize=8)
            ax.tick_params(labelsize=7.5)
            if c == 0:
                ax.set_ylabel('PSD, dB', fontsize=8.5)
    fig.suptitle(f'Example windows: {band_label(lo, hi)}', x=0.01, ha='left', fontweight='semibold', fontsize=13)
    key = [plt.Line2D([], [], color=LINKCOL[t], lw=1.2, label=f'received, {SETNAME[t]}') for t in TAGS] + \\
          [plt.Line2D([], [], color=GROUND_TRUTH, lw=1.6, label='ground truth (visual aid only)')]
    fig.legend(handles=key, loc='upper right', ncol=4, fontsize=9, bbox_to_anchor=(0.99, 0.995))
    fig.subplots_adjust(top=0.9, bottom=0.05); save(fig, f'9{"abc"[j]}_examples_{name}'); plt.show()
""")

md("""
## 10. Dataset flags

Accuracy by the dataset's timing status and by its `pipeline_flagged` column, for the main models. Schedule-inferred
slots are interpolated positions between timing anchors, not absent transmissions (dataset README).
""")
code("""
rows = {}
for k in MAIN:
    for t in TAGS:
        R = RES[MODELS[k]][f'real_{t}']
        for col, d in (('timing', R['by_timing']), ('flagged', R['by_flagged'])):
            for q, v in d.items():
                rows.setdefault((SETNAME[t], col, q), {})['observations'] = v['n']
                rows[(SETNAME[t], col, q)]['median SINR, dB'] = v['median_sinr_db']
                rows[(SETNAME[t], col, q)][k] = v['acc']
fl = pd.DataFrame(rows).T
fl.index.names = ['link', 'column', 'value']
display(fl.style.format({**{k: '{:.1%}' for k in MAIN}, 'observations': '{:,.0f}', 'median SINR, dB': '{:.1f}'}))
""")

nbf.write(nb, os.path.join(EXP, 'compare_1023.ipynb'))
print('wrote notebook')
