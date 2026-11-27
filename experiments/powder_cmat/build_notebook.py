"""Generate compare_powder.ipynb: baseline T-PRIME vs CMAT T-PRIME with measured POWDER channels.

Reads results/results.json, results/preds_*.npz and results/test_meta.npz (eval_powder.py), the channel library
(data/POWDER_CHANNELS) and the training histories (checkpoints/*/history.json).
"""
import os
import nbformat as nbf

EXP = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook()
nb.metadata['kernelspec'] = {'name': 'tprime', 'display_name': 'Python (tprime venv)', 'language': 'python'}  # ~/venvs/tprime
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# T-PRIME baseline vs CMAT on the POWDER testbed

The same experiment as the HCRO study (`~/t-prime-ext/cmat_hcro`, `results/hcro_final`), with the channel
library measured on POWDER (`/mnt/hdd/waveform_datasets/POWDER_sounding_2026-10-09`, Shout `save_iq_w_tx`, 3375 MHz, B210 rooftop nodes).

* **Baseline**: T-PRIME transformer on the synthetic waveforms (`HCRO_SYNTH_v2`, the same site-independent crops
  as HCRO) + AWGN.
* **CMAT**: identical model, split and hyperparameters, plus convolution with a measured POWDER channel estimate
  before the AWGN (`apply_channel_via_fft`, shift-fixed).
* **CMAT, physical mapping**: as CMAT, with `--chan_mapping physical`. `apply_channel_via_fft` places the
  15 kHz channel estimate on the window's 30 kHz FFT bins. That stretches the channel 2x in frequency and halves
  every delay (a 20-sample echo comes out at 10 samples). The physical mapping samples the estimate at each bin's
  true frequency instead. This is not part of the published CMAT recipe; it is here to test whether the mapping
  matters.
* Both are trained twice: AWGN **5-30 dB** (the HCRO setting) and **-10-30 dB** (the POWDER captures are low-SNR).
* **CMAT (HCRO channels)**: the HCRO `ssmfix_shiftfix_cmat` checkpoint, trained with the HCRO channels, is
  included as a cross-site reference. The HCRO baseline is the same recipe as the POWDER 5-30 dB baseline.

**What POWDER can and cannot test.** The POWDER data contains only the OFDM sounding waveform. No other class
was transmitted, so a real multi-class synthetic-to-real gap cannot be measured at POWDER. The notebook uses
three test sets:
1. **Emulated POWDER**: all six classes through *held-out* measured POWDER channels (physical linear convolution
   at 30.72 MS/s) + AWGN, with the same crops through AWGN only as the paired reference.
2. **Real POWDER OFDM**: over-the-air OFDM windows from the captures not used for training channels (one class).
3. **Real HCRO**: the six-class X410 test set from the HCRO study (cross-site).

**Channel split.** Training channels come from the `peaknorm` sessions (TX file `OFDM_x50_peak.bin`, which is the
synthetic OFDM frame) on links moran->ustar and ustar->ebc (36 per-frame estimates, ~15 dB estimate SNR).
The held-out channels and the real OFDM test come from the other captures. Most of them are from the
`normal` sessions (TX file `OFDM_x50.bin`, which arrives distorted, see section 1), on links moran->ustar (*seen*),
ustar->moran (*reverse*), moran->ebc and moran->guesthouse (*unseen*).
""")

code("""
import json, os, csv
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

EXP = __EXP__
RESULTS_DIR = os.environ.get('POWDER_RESULTS', os.path.join(EXP, 'results'))
CHAN_DIR = os.path.join(EXP, 'data/POWDER_CHANNELS')
FIG_DIR = os.path.join(RESULTS_DIR, 'figures'); os.makedirs(FIG_DIR, exist_ok=True)
RUNS = {  # display name -> (run name in results.json, training AWGN range)
    'Baseline': ('powder_baseline', '5-30'), 'CMAT': ('powder_cmat', '5-30'),
    'CMAT physical': ('powder_cmatphys', '5-30'),
    'Baseline -10': ('powder_lowsnr_baseline', '-10-30'), 'CMAT -10': ('powder_lowsnr_cmat', '-10-30'),
    'CMAT physical -10': ('powder_lowsnr_cmatphys', '-10-30'),
    'CMAT (HCRO channels)': ('hcro:ssmfix_shiftfix_cmat', '5-30'),
}
RES = json.load(open(os.path.join(RESULTS_DIR, 'results.json')))
PRED = {k: np.load(os.path.join(RESULTS_DIR, f'preds_{v.replace(":", "_")}.npz')) for k, (v, _) in RUNS.items()}
META = np.load(os.path.join(RESULTS_DIR, 'test_meta.npz'))
CLASSES = list(META['classes'])
CLASS_LABEL = {'5GNR': '5G NR', 'LoRa': 'LoRa', 'Nbiot': 'NB-IoT', 'OFDM': 'OFDM', 'ssm': 'SSM', 'Zigbee': 'Zigbee'}
OFDM = CLASSES.index('OFDM')
IDX = pd.read_csv(os.path.join(CHAN_DIR, 'index.csv'))
""".replace('__EXP__', repr(EXP)))

code("""
# --- style: reference palette slots fixed per model family; training range shown by line style ---
INK, INK2, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
FAMILY_COLOR = {'Baseline': '#2a78d6', 'CMAT': '#eb6834', 'CMAT (HCRO channels)': '#1baf7a',
                'CMAT physical': '#eda100'}  # reference palette slots 1-4, fixed per model family
COLORS = {k: FAMILY_COLOR[k.replace(' -10', '')] for k in RUNS}
STYLE = {k: '--' if k.endswith('-10') else '-' for k in RUNS}
LABEL = {k: (k.replace(' -10', '') + ', AWGN -10-30 dB' if k.endswith('-10') else
             k + ', AWGN 5-30 dB' if k != 'CMAT (HCRO channels)' else k) for k in RUNS}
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

def grouped_bars(ax, groups, series, values, fmt='{:.0%}'):
    n, x = len(series), np.arange(len(groups))
    w = 0.8 / n
    for i, s in enumerate(series):
        v = values[s]
        bars = ax.bar(x + (i - (n - 1) / 2) * w, v, w, color=COLORS[s], label=LABEL[s], edgecolor=SURFACE,
                      linewidth=2, hatch='//' if STYLE[s] == '--' else None)
        for b, vv in zip(bars, v):
            if not np.isnan(vv):
                ax.annotate(fmt.format(vv), (b.get_x() + b.get_width() / 2, vv), xytext=(0, 2),
                            textcoords='offset points', ha='center', va='bottom', fontsize=7, color=INK2)
    ax.set_xticks(x, groups)
""")

md("""
## 1. The POWDER channel library

Each estimate is the LS channel over the 13 known symbols of one OFDM frame (reference + 12 data). CIR taps outside
[-16, 256) samples are zeroed. The estimate is then scaled to unit mean power. The estimate SNR is measured
from the CIR taps far outside the delay spread.

Why not the MATLAB receiver's reference-symbol-only estimate? The POWDER links are 5-20 dB weaker than the HCRO
capture. The reference symbol has a 15.7 dB PAPR, so it is the most distorted symbol in the overdriven
`OFDM_x50.bin` sessions. Reference-only estimates come out at -5 to -10 dB SNR. The table lists each capture.
""")
code("""
cap = (IDX.groupby(['variant', 'link', 'rep'])
          .agg(frames=('file', 'size'), split=('split', lambda s: ','.join(sorted(set(s.fillna(''))))),
               cfo_hz=('cfo_hz', 'first'), noise_floor_db=('noise_floor_db', 'first'),
               est_snr_db=('snr_db', 'median')).reset_index())
display(cap.style.format({'cfo_hz': '{:.0f}', 'noise_floor_db': '{:.1f}', 'est_snr_db': '{:.1f}'}))

f_mhz = np.r_[np.arange(-600, 0), np.arange(1, 601)] * 15e-3
fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, split, title in ((axes[0], 'train', 'Training channels (peaknorm sessions)'),
                         (axes[1], 'heldout', 'Held-out channels (normal sessions)')):
    sub = IDX[IDX.split == split]
    for i, (link, g) in enumerate(sub.groupby('link')):
        H = np.stack([sio.loadmat(os.path.join(CHAN_DIR, 'all', f))['chanEstCurrent'].ravel() for f in g.file])
        db = 20 * np.log10(np.abs(H) + 1e-9)
        col = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100'][i]
        ax.fill_between(f_mhz, np.percentile(db, 10, 0), np.percentile(db, 90, 0), color=col, alpha=0.18, lw=0)
        ax.plot(f_mhz, np.median(db, 0), color=col, lw=1.2, label=f'{link} (n={len(g)})')
    ax.set(title=title, xlabel='frequency offset, MHz', ylim=(-30, 12))
    ax.legend(loc='lower left', fontsize=8)
axes[0].set_ylabel('|H|, dB (unit mean power)')
fig.tight_layout(); save(fig, '1_channels'); plt.show()
""")

code("""
# How frequency-selective are the libraries? (HCRO = the 308 estimates the HCRO CMAT run used)
import sys; sys.path.insert(0, EXP)
from powder_common import to_cir
def selectivity(d):
    rms, sd, fade = [], [], []
    for f in sorted(x for x in os.listdir(d) if x.endswith('.mat')):
        H = sio.loadmat(os.path.join(d, f))['chanEstCurrent'].ravel(); H = H / np.sqrt(np.mean(np.abs(H) ** 2))
        p = np.abs(np.roll(to_cir(H), 64)[:464]) ** 2; t = np.arange(464) - 64
        p = p * (p > p.max() * 10 ** -2.5)                 # taps within 25 dB of the strongest
        mu = (p * t).sum() / p.sum(); rms.append(np.sqrt((p * (t - mu) ** 2).sum() / p.sum()) / 30.72)
        db = 20 * np.log10(np.abs(H)); sd.append(db.std()); fade.append((db < -10).mean())
    return {'estimates': len(rms), 'RMS delay spread, us': np.median(rms), 'std of |H|, dB': np.median(sd),
            'subcarriers in >10 dB fade': np.median(fade)}
sel = pd.DataFrame({'HCRO (0937 OFDM)': selectivity(os.path.expanduser('~/t-prime-ext/data/HCRO_CHANNELS/0937_OFDM')),
                    'POWDER train': selectivity(os.path.join(CHAN_DIR, 'train')),
                    'POWDER held-out': selectivity(os.path.join(CHAN_DIR, 'heldout'))}).T
display(sel.style.format({'estimates': '{:.0f}', 'RMS delay spread, us': '{:.2f}', 'std of |H|, dB': '{:.1f}',
                          'subcarriers in >10 dB fade': '{:.1%}'}))
""")

md("""
## 2. Training curves
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for k, (run, _) in RUNS.items():
    if run.startswith('hcro:'):
        continue
    h = pd.DataFrame(json.load(open(os.path.join(EXP, 'checkpoints', run, 'history.json'))))
    best = h.loc[h.val_loss.idxmin()]
    for ax, col in zip(axes, ('val_loss', 'val_acc')):
        ax.plot(h.epoch, h[col], STYLE[k], color=COLORS[k], label=LABEL[k], lw=1.5)
        ax.plot(best.epoch, best[col], 'o', ms=8, color=COLORS[k], mec=SURFACE, mew=2)
axes[0].set(title='Validation loss', xlabel='epoch', yscale='log')
axes[1].set(title='Validation accuracy', xlabel='epoch'); axes[1].yaxis.set_major_formatter(PCT)
axes[1].legend(loc='lower right', fontsize=8)
fig.text(0.01, -0.03, 'Validation uses each run\\'s own training augmentation, so the curves are not comparable '
         'across runs. Dots mark the saved (best-loss) checkpoint.', fontsize=8, color=MUTED)
fig.tight_layout(); save(fig, '2_training_curves'); plt.show()
""")

md("""
## 3. Headline

* **val AWGN**: synthetic validation windows, AWGN 5-30 dB.
* **Emulated POWDER**: mean accuracy over the 0-25 dB SNR grid points, six classes, held-out POWDER channels.
* **Real POWDER OFDM**: over-the-air OFDM windows at SNR >= 0 dB (one class, so this is OFDM recall).
* **Real HCRO**: six classes, windows at SNR >= 5 dB (the HCRO headline metric).
""")
code("""
def em_mean(R, var, lo=0):
    return np.mean([v['acc'] for s, v in R[f'emulated_{var}']['by_snr'].items() if float(s) >= lo])
metrics = {'val AWGN': lambda R: R['val_awgn']['acc'],
           'Emulated POWDER\\n(AWGN only)': lambda R: em_mean(R, 'awgn'),
           'Emulated POWDER\\n(measured channels)': lambda R: em_mean(R, 'chan'),
           'Real POWDER OFDM\\nSNR \\u2265 0 dB': lambda R: R['powder_real']['snr_ge_0dB']['acc'],
           'Real HCRO\\nSNR \\u2265 5 dB': lambda R: R['hcro_real_snr_ge_5dB']['acc']}
head = pd.DataFrame({k: {m: f(RES[v]) for m, f in metrics.items()} for k, (v, _) in RUNS.items()})
fig, ax = plt.subplots(figsize=(14, 4.4))
grouped_bars(ax, list(metrics), list(RUNS), {k: head[k].values for k in RUNS})
ax.set_ylim(0, 1.1); ax.yaxis.set_major_formatter(PCT); ax.set_ylabel('accuracy')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=8)
ax.set_title('Accuracy by test set')
fig.tight_layout(); save(fig, '3_headline'); plt.show()
display(head.rename(index=lambda s: s.replace('\\n', ' ')).style.format('{:.1%}'))
""")

md("""
## 4. Emulated POWDER: the synthetic-to-POWDER-channel gap, all classes

Solid lines are the measured held-out channels plus AWGN. Thin dotted lines are the same crops with AWGN only.
The vertical distance between the two is the accuracy lost to the POWDER channel at equal SNR.

**Caveat for 5G NR.** The sounding OFDM only measures the channel over +-9 MHz. 5G NR extends to +-9.09 MHz, and
the models separate it from OFDM (+-8.9 MHz) largely by that band edge. Beyond the measured band the emulation holds
the outermost measured response. If the response is instead set to zero, baseline 5G NR recall falls from ~99% to
81% even with a flat channel. The 5G NR numbers therefore depend on an unmeasured part of the channel.
""")
code("""
snrs = sorted(float(s) for s in RES['powder_baseline']['emulated_chan']['by_snr'])
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True)
for ax, keys, title in ((axes[0], ['Baseline', 'CMAT', 'CMAT physical', 'CMAT (HCRO channels)'],
                         'Trained with AWGN 5-30 dB'),
                        (axes[1], ['Baseline -10', 'CMAT -10', 'CMAT physical -10'], 'Trained with AWGN -10-30 dB')):
    for k in keys:
        R = RES[RUNS[k][0]]
        ax.plot(snrs, [R['emulated_chan']['by_snr'][f'{s:g}']['acc'] for s in snrs], '-o', color=COLORS[k],
                ms=7, mec=SURFACE, mew=2, label=k.replace(' -10', '') + ', measured channels')
        ax.plot(snrs, [R['emulated_awgn']['by_snr'][f'{s:g}']['acc'] for s in snrs], ':', color=COLORS[k], lw=1.3,
                label=k.replace(' -10', '') + ', AWGN only')
    ax.set(title=title, xlabel='SNR, dB', xlim=(-10.5, 25.5), ylim=(0, 1.04))
    ax.yaxis.set_major_formatter(PCT); ax.legend(loc='lower right', fontsize=8)
axes[0].set_ylabel('accuracy, six classes')
fig.tight_layout(); save(fig, '4a_emulated_acc_vs_snr'); plt.show()
""")
code("""
# per-class accuracy, emulated with measured channels, SNR 5-25 dB pooled
ye, se = META['em_y'], META['em_snr']
mk = se >= 5
fig, ax = plt.subplots(figsize=(14, 4.2))
vals = {k: [(PRED[k]['em_chan_p'][mk & (ye == i)] == i).mean() for i in range(len(CLASSES))] for k in RUNS}
grouped_bars(ax, [CLASS_LABEL[c] for c in CLASSES], list(RUNS), vals)
ax.set_ylim(0, 1.12); ax.yaxis.set_major_formatter(PCT); ax.set_ylabel('recall')
ax.set_title('Emulated POWDER per-class recall, SNR 5-25 dB')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8)
fig.tight_layout(); save(fig, '4b_emulated_per_class'); plt.show()

def conf(y, p):
    cm = np.zeros((len(CLASSES), len(CLASSES)))
    np.add.at(cm, (y, p), 1)
    return cm / np.maximum(cm.sum(1, keepdims=True), 1)
def plot_cm(ax, cm, title):
    ax.imshow(cm, cmap=SEQ_BLUE, vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), [CLASS_LABEL[c] for c in CLASSES], rotation=45, ha='right')
    ax.set_yticks(range(len(CLASSES)), [CLASS_LABEL[c] for c in CLASSES]); ax.grid(False)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j] >= 0.005:
                ax.text(j, i, f'{cm[i, j]:.0%}', ha='center', va='center', fontsize=8,
                        color='#ffffff' if cm[i, j] > 0.55 else INK)
    ax.set(title=title, xlabel='predicted', ylabel='true')
keys = ['Baseline', 'CMAT', 'CMAT physical', 'CMAT (HCRO channels)']
fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4.6))
for ax, k in zip(axes, keys):
    plot_cm(ax, conf(ye[mk], PRED[k]['em_chan_p'][mk]), LABEL[k].replace(', AWGN', '\\nAWGN'))
fig.suptitle('Emulated POWDER confusion, SNR 5-25 dB', x=0.01, ha='left', fontweight='semibold')
fig.tight_layout(); save(fig, '4c_emulated_confusion'); plt.show()
""")

md("""
## 5. Real POWDER OFDM captures

This is the only real POWDER signal, so the score is OFDM recall. Most windows are below 5 dB wideband SNR.
Windows in the `peaknorm` captures used for testing sit at -10 to -19 dB. Bins with fewer than 100 windows are
not plotted.
""")
code("""
edges = np.array([-10, -5, 0, 5, 10, 15, 20, 25])
centers = (edges[:-1] + edges[1:]) / 2
rs = META['real_snr']
fig, ax = plt.subplots(figsize=(10, 4.2))
for k in RUNS:
    p = PRED[k]['real_p']
    acc, n = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (rs >= lo) & (rs < hi)
        n.append(m.sum()); acc.append((p[m] == OFDM).mean() if m.sum() >= 100 else np.nan)
    ax.plot(centers, acc, STYLE[k] + 'o', color=COLORS[k], ms=7, mec=SURFACE, mew=2, label=LABEL[k])
ax.set_xticks(centers, [f'{lo:g} to {hi:g}\\nn={nn}' for lo, hi, nn in zip(edges[:-1], edges[1:], n)], fontsize=8)
ax.set(xlabel='estimated wideband SNR of window, dB', ylabel='OFDM recall', ylim=(0, 1.05),
       title='Real POWDER OFDM accuracy vs SNR')
ax.yaxis.set_major_formatter(PCT); ax.legend(loc='upper left', fontsize=8)
fig.tight_layout(); save(fig, '5a_real_acc_vs_snr'); plt.show()

# what are the missed OFDM windows called? (SNR >= 0 dB)
mk = rs >= 0
dist = pd.DataFrame({LABEL[k]: [(PRED[k]['real_p'][mk] == i).mean() for i in range(len(CLASSES))] for k in RUNS},
                    index=[CLASS_LABEL[c] for c in CLASSES])
display(dist.T.style.format('{:.1%}').set_caption('Predicted class of real POWDER OFDM windows, SNR >= 0 dB'))

rows = []
for fn in np.unique(META['real_fname']):
    m = META['real_fname'] == fn
    st = META['real_link_status'][m][0]
    rows.append({'capture': fn, 'link status': st, 'median SNR, dB': np.median(rs[m]),
                 **{LABEL[k]: (PRED[k]['real_p'][m] == OFDM).mean() for k in RUNS}})
per_cap = pd.DataFrame(rows).sort_values('median SNR, dB', ascending=False).set_index('capture')
display(per_cap.style.format({c: '{:.1%}' for c in per_cap.columns[2:]} | {'median SNR, dB': '{:.1f}'}))
""")

md("""
## 6. Does the emulation match the air?

This plot compares real OFDM recall with emulated OFDM recall on the same four links, using the held-out channels
measured from those captures, by SNR bin. If the curves agree, the emulated multi-class numbers in section 4 are a
reasonable stand-in for real POWDER captures of the other classes. One caveat: the real `normal`-session OFDM went
through an overdriven transmitter, while the emulated OFDM is the clean synthetic frame.
""")
code("""
em_link = META['em_link']; ofdm_em = ye == OFDM
normal = META['real_variant'] == 'normal'
keys = ['Baseline', 'CMAT', 'CMAT physical', 'CMAT physical -10']
fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4), sharey=True)
e2 = np.array([-10, -5, 0, 5, 10])
c2 = (e2[:-1] + e2[1:]) / 2
for ax, k in zip(axes, keys):
    real_acc = [(PRED[k]['real_p'][normal & (rs >= lo) & (rs < hi)] == OFDM).mean()
                if (normal & (rs >= lo) & (rs < hi)).sum() >= 100 else np.nan for lo, hi in zip(e2[:-1], e2[1:])]
    em_acc = [(PRED[k]['em_chan_p'][ofdm_em & (se >= lo) & (se < hi)] == OFDM).mean() for lo, hi in zip(e2[:-1], e2[1:])]
    ax.plot(c2, real_acc, '-o', color=COLORS[k], ms=7, mec=SURFACE, mew=2, label='real OFDM, air')
    ax.plot(c2, em_acc, ':s', color=COLORS[k], ms=6, mec=SURFACE, mew=2, label='emulated OFDM, held-out channels')
    ax.set(title=LABEL[k], xlabel='SNR, dB', ylim=(0, 1.05)); ax.yaxis.set_major_formatter(PCT)
    ax.set_xticks(c2, [f'{lo:g} to {hi:g}' for lo, hi in zip(e2[:-1], e2[1:])])
axes[0].set_ylabel('OFDM recall'); axes[0].legend(loc='lower right', fontsize=8)
fig.tight_layout(); save(fig, '6_emulation_vs_air'); plt.show()
""")

md("""
## 7. Cross-site: the HCRO real captures

Does a model trained with POWDER channels transfer to a different site (HCRO, X410), and how does it compare with
CMAT trained on HCRO's own channels? The HCRO numbers for the baseline and HCRO-CMAT recipes reproduce
`~/t-prime-ext/results/hcro_final` exactly.
""")
code("""
hy, hs = META['hcro_y'], META['hcro_snr']
mk = hs >= 5
fig, ax = plt.subplots(figsize=(14, 4.2))
vals = {k: [(PRED[k]['hcro_p'][mk & (hy == i)] == i).mean() for i in range(len(CLASSES))] for k in RUNS}
grouped_bars(ax, [CLASS_LABEL[c] for c in CLASSES], list(RUNS), vals)
ax.set_ylim(0, 1.12); ax.yaxis.set_major_formatter(PCT); ax.set_ylabel('recall')
ax.set_title('Real HCRO per-class recall, SNR \\u2265 5 dB')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8)
fig.tight_layout(); save(fig, '7_hcro_per_class'); plt.show()
""")

md("## 8. Tables")
code("""
tbl = pd.DataFrame({LABEL[k]: {
    'val clean': RES[v]['val_clean']['acc'], 'val AWGN 5-30': RES[v]['val_awgn']['acc'],
    'val CMAT (POWDER train channels)': RES[v]['val_cmat_powder']['acc'],
    'val CMAT physical mapping (POWDER train channels)': RES[v]['val_cmatphys_powder']['acc'],
    **{f'emulated chan @{s:g} dB': RES[v]['emulated_chan']['by_snr'][f'{s:g}']['acc'] for s in snrs},
    **{f'emulated AWGN @{s:g} dB': RES[v]['emulated_awgn']['by_snr'][f'{s:g}']['acc'] for s in snrs},
    'real POWDER OFDM, all': RES[v]['powder_real']['all']['acc'],
    'real POWDER OFDM, SNR>=0': RES[v]['powder_real']['snr_ge_0dB']['acc'],
    'real POWDER OFDM, SNR>=5': RES[v]['powder_real']['snr_ge_5dB']['acc'],
    'real HCRO, all': RES[v]['hcro_real_all']['acc'], 'real HCRO, SNR>=5': RES[v]['hcro_real_snr_ge_5dB']['acc'],
    'real HCRO, SNR>=5 balanced': RES[v]['hcro_real_snr_ge_5dB']['balanced_acc']} for k, (v, _) in RUNS.items()})
display(tbl.style.format('{:.1%}'))
""")

nbf.write(nb, os.path.join(EXP, 'compare_powder.ipynb'))
print('wrote notebook')
