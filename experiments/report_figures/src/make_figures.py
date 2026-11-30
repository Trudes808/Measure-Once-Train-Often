"""Generate every figure of the report_figures packet as PDF and PNG, with the plotted numbers as CSV.

    python make_figures.py                      # everything
    python make_figures.py --only hcro          # the steps whose name contains 'hcro'
    python make_figures.py --only all_days      # POWDER, all days combined (figures/powder/all_days)
    python make_figures.py --only noise_class   # the 33-class models (figures/with_noise_class)

Figures are sized for a two-column paper: 7.16 in (text width) or 3.5 in (one column), 7-8 pt text.
Accuracy counts transformer observations (two per 1024-sample window). Accuracy-vs-SNR plots use 5 dB bins from
-10 to 25 dB, drawn at the bin centres, and leave out bins with fewer than 200 observations.
"""
import argparse, glob, json, os, shutil, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from packet_common import *   # noqa: F401,F403
from packet_common import _npz, _res

ENV_ORDER = ['HCRO', 'InH', 'POWDER']
ROW_LABEL = {
    ('HCRO', 'HCRO captures'): 'HCRO · X410 captures',
    ('HCRO', 'HCRO captures, noise-class variant'): 'HCRO · noise-class variant',
    ('InH', 'Package A (13 runs)'): 'InH · package A',
    ('InH', 'Package B (13 runs)'): 'InH · package B',
    ('2026-10-09', 'Emulated: synthetic through held-out measured channels'): 'POWDER 10-09 · emulated, six classes',
    ('2026-10-09', 'Real OFDM sounding only'): 'POWDER 10-09 · real OFDM sounding',
    ('2026-10-16', 'Moran TX (-> guesthouse, ustar)'): 'POWDER 10-16 · Moran TX',
    ('2026-10-16', 'USTAR TX (-> moran, ebc)'): 'POWDER 10-16 · USTAR TX',
    ('2026-10-23', 'Moran -> USTAR roof'): 'POWDER 10-23 · Moran → USTAR roof',
    ('2026-10-23', 'EBC -> Guesthouse'): 'POWDER 10-23 · EBC → Guesthouse',
    ('2026-10-23', 'Guesthouse -> EBC'): 'POWDER 10-23 · Guesthouse → EBC',
    ('2026-11-07', 'Moran -> USTAR roof, TX gain 40-75 dB'): 'POWDER 11-07 · Moran → USTAR roof',
    ('2026-11-07', 'EBC -> Guesthouse, TX gain 55-75 dB'): 'POWDER 11-07 · EBC → Guesthouse',
    ('2026-11-07', 'Guesthouse -> EBC, TX gain 60-75 dB'): 'POWDER 11-07 · Guesthouse → EBC',
}
INH_SCENARIO = {'1': 'LOS\n2.2 m', '2': 'NLOS\n2.2 m', '3': 'NLOS\n2.2 m\nflat board', '4': 'LOS\n2.2 m\nreflector',
                '5': 'LOS\n3.9 m\nreflector', '6': 'LOS\n3.9 m', '7': 'NLOS\n3.9 m\nslanted', '8': 'NLOS\n3.9 m\nblocked',
                '9': 'LOS\n9.1 m', '10': 'NLOS\n9.1 m', '10-1': 'NLOS\nnear door', '12': 'NLOS\ndoor,\nboard',
                '13': 'moving'}
INH_SCENARIO_1LINE = {k: v.replace('\n', ' ') for k, v in INH_SCENARIO.items()}
FAMILY = [('protocols', 0, 12), ('modulations', 12, 21), ('analog', 21, 24), ('radar', 24, 32)]   # CLASSES32 blocks


def points(diff):
    """A difference of two shares as signed points with one decimal; a difference that rounds to zero has no sign."""
    v = round(100 * float(diff), 1)
    return '0.0' if v == 0 else f'{v:+.1f}'.replace('-', '−')


def row_label(d):
    return ROW_LABEL[(d['env'] if d['env'] != 'POWDER' else d['campaign'], d['name'])]


def handle(name, style=None, label=None, ms=None, line=True):
    st = STYLE[name] if style is None else style
    return Line2D([], [], ls=st['ls'] if line else 'none', marker=st['marker'], color=st['color'], mfc=st['mfc'],
                  mec=st['color'], mew=1.1, label=label or name, **({'ms': ms} if ms else {}))


def top_legend(fig, names, styles=None, y=0.93):
    """One legend above all panels, for figures whose panels have no free corner."""
    fig.legend(handles=[handle(n, (styles or STYLE)[n]) for n in names], loc='lower center', bbox_to_anchor=(0.5, y),
               ncol=len(names), columnspacing=1.6, handletextpad=0.5)


def snr_axis(ax, xlabel, sparse=False):
    """sparse labels every other tick, for three panels across the text width."""
    ax.set(xlim=(-10, 25), ylim=(0, 1.02), xlabel=xlabel)
    ax.set_xticks(EDGES, [f'{e:g}'.replace('-', '−') if not sparse or e % 10 == 0 else '' for e in EDGES])
    ax.yaxis.set_major_formatter(PCT)


def acc_panel(ax, d, names, rows, panel, styles=None):
    """Accuracy vs SNR lines for the named models of test set d; appends the plotted numbers to rows."""
    for name in names:
        a, n = acc_bins(d['y'], d['pred'][name], d['snr'])
        line(ax, CENTERS, a, name, style=(styles or STYLE)[name])
        rows += [dict(panel=panel, model=name, snr_bin_db=f'{lo:g} to {hi:g}', accuracy=v, observations=k)
                 for lo, hi, v, k in zip(EDGES[:-1], EDGES[1:], a, n)]


def dots(ax, cats, series, names, styles=None, dodge=0.2):
    """One marker per model at each category, dodged sideways so that equal values stay visible."""
    x = np.arange(len(cats)); n = len(names)
    for i, name in enumerate(names):
        st = (styles or STYLE)[name]
        ax.plot(x + (i - (n - 1) / 2) * dodge, series[name], ls='none', marker=st['marker'], color=st['color'],
                mfc=st['mfc'], mec=st['color'], mew=1.1, label=name, clip_on=False, zorder=3)
    ax.set_xticks(x, cats); ax.grid(axis='x', visible=False)
    ax.set_xlim(-0.6, len(cats) - 0.4)


def hbars(ax, labels, values, colors, fmt='{:.0%}'):
    """Thin horizontal bars, one per model, value at the tip."""
    yy = np.arange(len(labels))
    ax.barh(yy, values, height=0.6, color=colors, edgecolor='none', zorder=3)
    for y, v in zip(yy, values):
        ax.text(v + 0.012, y, fmt.format(v), va='center', ha='left', fontsize=6.5, color=INK2)
    ax.set_yticks(yy, labels); ax.grid(axis='y', visible=False)
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.set_xlim(0, 1.09); ax.set_xticks(np.arange(0, 1.01, 0.25)); ax.xaxis.set_major_formatter(PCT)
    ax.tick_params(axis='y', length=0)


def confusion_panel(ax, y, p, classes, annotate=True, cell_fs=5.5, tick_fs=6, families=False, ylabels=True):
    k = len(classes)
    cm = confusion(y, p, k); present = cm.sum(1) > 0
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(np.where(present[:, None], cmn, np.nan), cmap=SEQ_BLUE, vmin=0, vmax=1, interpolation='nearest')
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in np.flatnonzero(~present):
        ax.add_patch(Rectangle((-0.5, i - 0.5), k, 1, facecolor=GRID, edgecolor='none'))
    if annotate:
        for i in np.flatnonzero(present):
            for j in range(k):
                if cmn[i, j] >= 0.01:
                    ax.text(j, i, f'{100 * cmn[i, j]:.0f}', ha='center', va='center', fontsize=cell_fs,
                            color='#ffffff' if cmn[i, j] > 0.55 else INK)
    if families:   # family blocks in place of the class names; the 33rd class of the noise variant is its own block
        fam = FAMILY + ([('noise', 32, 33)] if k == 33 else [])
        for _, lo, hi in fam[1:]:
            ax.axhline(lo - 0.5, color=SURFACE, lw=1.0); ax.axvline(lo - 0.5, color=SURFACE, lw=1.0)
        mids = [(lo + hi - 1) / 2 for _, lo, hi in fam]
        ax.set_xticks(mids, [('\n' if n in ('analog', 'noise') else '') + n for n, _, _ in fam], fontsize=tick_fs)
        ax.set_yticks(mids, [n for n, _, _ in fam] if ylabels else [''] * len(fam), fontsize=tick_fs)
        ax.tick_params(length=0)
    else:
        lbl = [short(c) for c in classes]
        ax.set_xticks(range(k), lbl, rotation=90, fontsize=tick_fs); ax.set_yticks(range(k), lbl, fontsize=tick_fs)
        ax.tick_params(length=0)
    return cmn, present


def confusion_csv(rows, cmn, present, classes, model):
    for i in np.flatnonzero(present):
        rows += [dict(model=model, true=classes[i], predicted=classes[j], share=cmn[i, j]) for j in range(len(classes))]


def synthetic_real_axis(ax, real='real captures'):
    """Shared dressing of the synthetic-validation vs real figures: three synthetic columns, two real ones."""
    ax.axvline(2.5, color=AXIS, lw=0.6)
    ax.set(ylim=(0, 1.02), ylabel='accuracy'); ax.yaxis.set_major_formatter(PCT); ax.tick_params(axis='x', labelsize=6.5)
    for x, t in ((1, 'synthetic validation'), (3.5, real)):
        ax.text(x, 1.04, t, transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color=INK2)
    ax.legend(loc='lower left', fontsize=6.5)


def pct_glyph(ax, y, v, color=BLUE, h=0.5):
    """5-95% line, 25-75% bar and a median tick for one distribution at row y."""
    q = np.nanpercentile(v, [5, 25, 50, 75, 95])
    ax.plot([q[0], q[4]], [y, y], color=color, lw=0.9, solid_capstyle='butt', zorder=2)
    ax.add_patch(Rectangle((q[1], y - h / 2), q[3] - q[1], h, facecolor=color, edgecolor='none', zorder=3))
    ax.plot([q[2], q[2]], [y - h / 2, y + h / 2], color=SURFACE, lw=1.2, zorder=4)
    return q


# ======================================================================================================================
# cross-environment
# ======================================================================================================================
def fig_accuracy_by_test_set(DATA):
    rows = []
    for d in DATA:
        m = d['snr'] >= 0
        rows.append(dict(test_set=row_label(d), environment=d['env'], observations_snr_ge_0=int(m.sum()),
                         **{r: acc(d['y'], d['pred'][r], m) for r in ROLES}))
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(W2, 0.215 * len(df) + 0.75))
    yy = np.arange(len(df))
    ax.hlines(yy, df[ROLES].min(axis=1), df[ROLES].max(axis=1), color=GRID, lw=1.4, zorder=1)
    for r in ROLES:
        st = STYLE[r]
        ax.plot(df[r], yy, ls='none', marker=st['marker'], color=st['color'], mfc=st['mfc'], mec=st['color'], mew=1.1,
                label=r, zorder=3)
    for e in ENV_ORDER[1:]:   # a thin rule between environments
        ax.axhline(np.flatnonzero(df.environment == e)[0] - 0.5, color=AXIS, lw=0.6)
    ax.set_yticks(yy, df.test_set); ax.invert_yaxis(); ax.grid(axis='y', visible=False); ax.tick_params(axis='y', length=0)
    ax.set(xlim=(0, 1.0), xlabel='accuracy at SNR ≥ 0 dB'); ax.xaxis.set_major_formatter(PCT)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.6, handletextpad=0.4)
    save(fig, 'cross_environment', 'accuracy_by_test_set', df)


def fig_snr_by_test_set(DATA):
    sets = [d for d in DATA if 'noise-class' not in d['name']]
    fig, ax = plt.subplots(figsize=(W2, 0.215 * len(sets) + 0.6))
    rows = []
    for y, d in enumerate(sets):
        q = pct_glyph(ax, y, np.clip(d['snr'], -30, 40))
        rows.append(dict(test_set=row_label(d), snr_measure=d['snr_measure'], observations=len(d['y']),
                         **{f'p{p}': v for p, v in zip((5, 25, 50, 75, 95), np.nanpercentile(d['snr'], [5, 25, 50, 75, 95]))},
                         share_ge_0_db=float(np.nanmean(d['snr'] >= 0))))
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    for e in ENV_ORDER[1:]:
        ax.axhline(next(i for i, d in enumerate(sets) if d['env'] == e) - 0.5, color=AXIS, lw=0.6)
    ax.set_yticks(range(len(sets)), [row_label(d) for d in sets]); ax.invert_yaxis()
    ax.grid(axis='y', visible=False); ax.tick_params(axis='y', length=0)
    ax.set(xlim=(-30, 40), xlabel='window SNR, dB')
    save(fig, 'cross_environment', 'snr_by_test_set', pd.DataFrame(rows))


def library_samples(folder):
    """A few estimates that span a library: one per lab run or link, and five at random for HCRO."""
    idx = library_index(folder)
    if folder == 'HCRO':
        files = list(np.random.default_rng(0).choice(idx.file.values, 5, replace=False))
    elif folder == 'InH':
        files = [g.file.iloc[len(g) // 2] for _, g in idx[idx.package == 'A'].groupby('run')]
    else:
        files = [g.file.iloc[len(g) // 2] for _, g in idx.groupby('link')]
    return idx, files


def fig_channel_libraries():
    fig = plt.figure(figsize=(W2, 4.1))
    gs = fig.add_gridspec(2, 20, height_ratios=[1.0, 0.8], hspace=0.6, wspace=1.2)
    stats, curves = [], []
    titles = ['HCRO', 'InH', 'POWDER 10-09', 'POWDER 10-23', 'POWDER 11-07']
    first = None
    for j, ((label, folder, env), t) in enumerate(zip(LIBRARIES, titles)):
        idx, files = library_samples(folder)
        ax = fig.add_subplot(gs[0, 4 * j:4 * j + 4], sharey=first); first = first or ax
        H = load_channels(folder, files)
        for h, f in zip(H, files):
            ax.plot(FREQ_MHZ, h, color=BLUE, lw=0.5, alpha=0.75)
            curves += [dict(library=t, file=f, frequency_offset_mhz=x, abs_h_db=v) for x, v in zip(FREQ_MHZ, h)]
        ax.set_title(t, fontsize=8); ax.set(xlim=(-9, 9), ylim=(-25, 9)); ax.set_xticks([-6, 0, 6])
        if j:
            plt.setp(ax.get_yticklabels(), visible=False)
        else:
            ax.set_ylabel('|H|, dB')
        if j == 2:
            ax.set_xlabel('frequency offset, MHz')
        for col in ('rms_delay_ns', 'std_absH_db'):
            q = np.percentile(idx[col], [5, 25, 50, 75, 95])
            stats.append(dict(library=t, estimates=len(idx), curves_shown=len(files), quantity=col,
                              **{f'p{p}': v for p, v in zip((5, 25, 50, 75, 95), q)}))
    for k, (col, xlabel, lim, log) in enumerate([('rms_delay_ns', 'RMS delay spread, ns', (25, 1200), True),
                                                 ('std_absH_db', 'standard deviation of |H|, dB', (0, 8), False)]):
        ax = fig.add_subplot(gs[1, 4 + 8 * k:12 + 8 * k])
        for y, (label, folder, env) in enumerate(LIBRARIES):
            pct_glyph(ax, y, library_index(folder)[col].values)
        ax.set_yticks(range(len(LIBRARIES)), [f'{t}, {len(library_index(f)):,} estimates' for t, (_, f, _) in zip(titles, LIBRARIES)]
                      if k == 0 else [''] * len(LIBRARIES))
        ax.invert_yaxis(); ax.grid(axis='y', visible=False); ax.tick_params(axis='y', length=0)
        if log:
            ax.set_xscale('log'); ax.set_xticks([30, 100, 300, 1000], ['30', '100', '300', '1000'])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set(xlim=lim, xlabel=xlabel)
    save(fig, 'cross_environment', 'channel_libraries', pd.DataFrame(stats))
    pd.DataFrame(curves).to_csv(os.path.join(DATA_DIR, 'channel_libraries_curves.csv'), index=False)


def fig_per_waveform(DATA):
    s32 = [d for d in DATA if d['family'] == '32']
    hcro = next(d for d in DATA if d['name'] == 'HCRO captures')
    inv32 = {v: k for k, v in HCRO_TO_32.items()}
    hls = {B: DOT, BA: DASH, CM: DASH}
    MIN_N = 20

    def curve(sets, cname, role):
        vals = np.full((len(sets), len(CENTERS)), np.nan); nobs = np.zeros(len(CENTERS), int)
        for j, d in enumerate(sets):
            if cname not in d['classes']:
                continue
            i = d['classes'].index(cname)
            y, s, p = d['y'], d['snr'], d['pred'][role]
            for b, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
                m = (y == i) & (s >= lo) & (s < hi)
                if m.sum() >= MIN_N:
                    vals[j, b] = np.mean(p[m] == i); nobs[b] += m.sum()
        with np.errstate(all='ignore'), __import__('warnings').catch_warnings():
            __import__('warnings').simplefilter('ignore')
            return np.nanmean(vals, 0), (~np.isnan(vals)).sum(0), nobs

    rows = []
    fig, axes = plt.subplots(8, 4, figsize=(W2, 9.3), sharex=True, sharey=True)
    for ax, c in zip(axes.ravel(), CLASSES32):
        for r in ROLES:
            a, ns, no = curve(s32, c, r)
            st = STYLE[r]
            ax.plot(CENTERS, a, ls=st['ls'], marker=st['marker'], color=st['color'], mfc=st['mfc'], mec=st['color'],
                    ms=3.2, mew=0.9, lw=1.2, zorder=3)
            rows += [dict(waveform=c, model=r, source='32-class sets, mean', snr_bin_db=f'{lo:g} to {hi:g}', accuracy=v,
                          sets=n, observations=o) for lo, hi, v, n, o in zip(EDGES[:-1], EDGES[1:], a, ns, no)]
            if c in inv32:
                h, hn, ho = curve([hcro], inv32[c], r)
                ax.plot(CENTERS, h, ls=hls[r], marker='s', color=st['color'], mfc=SURFACE, mec=st['color'], ms=2.6,
                        mew=0.8, lw=0.8, zorder=2)
                rows += [dict(waveform=c, model=r, source='HCRO, 6-class', snr_bin_db=f'{lo:g} to {hi:g}', accuracy=v,
                              sets=n, observations=o) for lo, hi, v, n, o in zip(EDGES[:-1], EDGES[1:], h, hn, ho)]
        ax.set_title(short(c), fontsize=7.5, pad=2)
        ax.set(ylim=(0, 1.04), xlim=(-10, 25)); ax.set_xticks([-10, 0, 10, 20]); ax.set_yticks([0, 0.5, 1.0])
        ax.yaxis.set_major_formatter(PCT); ax.tick_params(labelsize=6.5)
    for ax in axes[-1]:
        ax.set_xlabel('SINR, dB', fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel('accuracy', fontsize=7.5)
    key = [handle(r, label=f'{r}, mean of the 32-class test sets', ms=4) for r in ROLES] + \
          [Line2D([], [], ls=hls[r], marker='s', color=STYLE[r]['color'], mfc=SURFACE, mec=STYLE[r]['color'], ms=3.2,
                  mew=0.8, lw=0.8, label=f'{r}, HCRO six-class models') for r in ROLES]
    fig.legend(handles=key, loc='lower center', bbox_to_anchor=(0.5, 0.985), ncol=2, fontsize=7, columnspacing=2)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.975, bottom=0.045, hspace=0.42, wspace=0.12)
    save(fig, 'cross_environment', 'per_waveform_accuracy_vs_sinr', pd.DataFrame(rows))


def pooled(sets, m_fn=lambda d: d['snr'] >= 0):
    y = np.concatenate([d['y'][m_fn(d)] for d in sets])
    return y, {r: np.concatenate([d['pred'][r][m_fn(d)] for d in sets]) for r in ROLES}


def fig_recall_heatmap(DATA):
    groups = [('InH\npackage A', [d for d in DATA if d['name'].startswith('Package A')]),
              ('InH\npackage B', [d for d in DATA if d['name'].startswith('Package B')]),
              ('POWDER\n10-16', [d for d in DATA if d['campaign'] == '2026-10-16']),
              ('POWDER\n10-23', [d for d in DATA if d['campaign'] == '2026-10-23']),
              ('POWDER\n11-07', [d for d in DATA if d['campaign'] == '2026-11-07'])]
    M = np.full((32, len(groups) * 3), np.nan); rows = []
    for g, (gname, sets) in enumerate(groups):
        y, pred = pooled(sets)
        for r_i, r in enumerate(ROLES):
            rec = recall_per_class(y, pred[r], 32, min_n=50)
            M[:, 3 * g + r_i] = rec
            rows += [dict(test_sets=gname.replace('\n', ' '), model=r, waveform=c, recall=v, observations=int((y == i).sum()))
                     for i, (c, v) in enumerate(zip(CLASSES32, rec))]
    fig, ax = plt.subplots(figsize=(W2, 6.6))
    ax.imshow(np.ma.masked_invalid(M), cmap=SEQ_BLUE, vmin=0, vmax=1, aspect='auto', interpolation='nearest')
    ax.set_facecolor(GRID); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(32):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f'{100 * M[i, j]:.0f}', ha='center', va='center', fontsize=6,
                        color='#ffffff' if M[i, j] > 0.55 else INK)
    for g in range(1, len(groups)):
        ax.axvline(3 * g - 0.5, color=SURFACE, lw=2.5)
    for _, lo, hi in FAMILY[1:]:
        ax.axhline(lo - 0.5, color=SURFACE, lw=1.5)
    ax.set_yticks(range(32), [short(c) for c in CLASSES32], fontsize=6.5)
    ax.set_xticks(range(M.shape[1]), ['Baseline', 'Baseline\n+ AWGN', 'CMAT\n+ AWGN'] * len(groups), fontsize=5.8)
    ax.tick_params(length=0); ax.xaxis.tick_top()
    for g, (gname, _) in enumerate(groups):
        ax.text(3 * g + 1, -2.4, gname.replace('\n', ' '), ha='center', va='bottom', fontsize=7.5, fontweight='semibold')
    save(fig, 'cross_environment', 'recall_by_waveform_and_environment', pd.DataFrame(rows))


def confusion_set(group, name, y, pred, classes, big_size=5.6, note=None):
    """A compact three-model figure, and for 32 classes one annotated matrix per model.
    note(role) replaces the accuracy line above a panel."""
    k = len(classes); rows = []
    small = k <= 10
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.75 if small else 2.72))
    for ax, r in zip(axes, ROLES):
        cmn, present = confusion_panel(ax, y, pred[r], classes, annotate=small, cell_fs=7, tick_fs=6.5 if small else 6,
                                       families=not small, ylabels=small or r == ROLES[0])
        confusion_csv(rows, cmn, present, classes, r)
        ax.set_title(r, pad=14); ax.set_xlabel('predicted')
        ax.text(0, 1.015, note(r) if note else f'accuracy {np.mean(pred[r] == y):.1%}', transform=ax.transAxes, fontsize=6.5,
                color=INK2, va='bottom')
    axes[0].set_ylabel('true')
    fig.subplots_adjust(wspace=0.32 if small else 0.08)
    save(fig, group, name, pd.DataFrame(rows))
    if not small:
        slug = {B: 'baseline', BA: 'baseline_awgn', CM: 'cmat_awgn'}
        for r in ROLES:
            fig, ax = plt.subplots(figsize=(big_size, big_size))
            confusion_panel(ax, y, pred[r], classes, annotate=True, cell_fs=4.6, tick_fs=6)
            ax.set_title(f'{r}', pad=14); ax.set(xlabel='predicted', ylabel='true')
            ax.text(0, 1.008, (f'{note(r)}; ' if note else f'accuracy {np.mean(pred[r] == y):.1%} over ') +
                    f'{len(y):,} observations; cell values in %', transform=ax.transAxes, fontsize=6.5, color=INK2, va='bottom')
            save(fig, group, f'{name}_{slug[r]}')


# ======================================================================================================================
# HCRO
# ======================================================================================================================
def hcro_meta():
    meta = {e['file_name']: e for f in glob.glob('/mnt/ssd/x410_recordings/CleanedData/*/metadata.json')
            for e in json.load(open(f))}

    def condition(fn):
        loc = meta[fn]['source_location']
        if 'OFDM2min' in fn or 'driving' in loc:
            return 'mobile'
        if loc.startswith('Gate'):
            return 'gate'
        return 'S2 fixed' if 'S2' in loc.split('/')[0] or loc.startswith('S2') else 'S5 fixed'
    return meta, condition


def fig_hcro(DATA):
    main, noise = load_hcro('main'), load_hcro('noise')
    # accuracy vs SNR
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.45), sharey=True)
    for ax, d, t in zip(axes, (main, noise), ('Six classes', 'Noise class in place of OFDM')):
        acc_panel(ax, d, ROLES, rows, t); ax.set_title(t); snr_axis(ax, 'wideband SNR, dB')
    axes[0].set_ylabel('accuracy'); axes[0].legend(loc='lower right')
    fig.subplots_adjust(wspace=0.08)
    save(fig, 'hcro', 'hcro_accuracy_vs_snr', pd.DataFrame(rows))
    # confusion matrices at SNR >= 0 dB
    m = main['snr'] >= 0
    confusion_set('hcro', 'hcro_confusion', main['y'][m], {r: p[m] for r, p in main['pred'].items()}, main['classes'])
    nz = noise['classes'].index('noise')
    sig, isn = noise['snr'] >= 0, noise['y'] == nz           # noise windows have no SNR: all of them are kept
    m = sig | isn
    confusion_set('hcro', 'hcro_noise_variant_confusion', noise['y'][m], {r: p[m] for r, p in noise['pred'].items()},
                  noise['classes'], note=lambda r: (f"signal {acc(noise['y'], noise['pred'][r], sig):.1%}, "
                                                    f"noise {acc(noise['y'], noise['pred'][r], isn):.1%}"))
    # recall per class
    m = main['snr'] >= 0
    rec = {r: recall_per_class(main['y'], main['pred'][r], 6, m) for r in ROLES}
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    dots(ax, [short(c) for c in main['classes']], rec, ROLES)
    ax.set(ylim=(0, 1.02), ylabel='recall at SNR ≥ 0 dB'); ax.yaxis.set_major_formatter(PCT)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0, handletextpad=0.3)
    save(fig, 'hcro', 'hcro_recall_per_class',
         pd.DataFrame([dict(waveform=c, model=r, recall=rec[r][i], observations=int((m & (main['y'] == i)).sum()))
                       for i, c in enumerate(main['classes']) for r in ROLES]))
    # synthetic validation vs real captures
    res = json.load(open(os.path.join(TPR, 'hcro_noaug', 'results.json')))
    key = {B: 'noaug', BA: 'ssmfix_baseline', CM: 'ssmfix_shiftfix_cmat'}
    cats = ['clean', '+ AWGN', '+ channels\n+ AWGN', 'SNR\n≥ 0 dB', 'all\nwindows']
    vals = {r: [res[key[r]]['val_clean']['acc'], res[key[r]]['val_awgn']['acc'], res[key[r]]['val_cmat']['acc'],
                acc(main['y'], main['pred'][r], main['snr'] >= 0), acc(main['y'], main['pred'][r])] for r in ROLES}
    fig, ax = plt.subplots(figsize=(W1, 2.45))
    dots(ax, cats, vals, ROLES)
    synthetic_real_axis(ax)
    save(fig, 'hcro', 'hcro_synthetic_vs_real',
         pd.DataFrame([dict(test=('synthetic validation, ' if i < 3 else 'real captures, ') + c.replace('\n', ' '), model=r, accuracy=v)
                       for r in ROLES for i, (c, v) in enumerate(zip(cats, vals[r]))]))
    # per capture
    meta, condition = hcro_meta()
    lab = {'5GNR': '5G NR', 'Nbiot': 'NB-IoT', 'ssm': 'SSM'}
    rows = []
    for fn in np.unique(main['fname']):
        m = (main['fname'] == fn) & (main['snr'] >= 0)
        if m.sum() < 50:
            continue
        st = meta[fn]['signal_type']
        head, tail = fn[:-4].split('.' + st + '.')
        rows.append(dict(waveform=lab.get(st, st), capture=head, start_s=float(tail.split('-')[0]), condition=condition(fn),
                         interference=meta[fn]['interference'], observations=int(m.sum()),
                         median_snr_db=float(np.median(main['snr'][m])),
                         **{r: acc(main['y'], main['pred'][r], m) for r in ROLES}))
    df = pd.DataFrame(rows).sort_values(['waveform', CM, 'capture'], ascending=[True, False, True]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(W2, 0.132 * len(df) + 0.75))
    yy = np.arange(len(df))
    ax.hlines(yy, df[ROLES].min(axis=1), df[ROLES].max(axis=1), color=GRID, lw=1.2, zorder=1)
    for r in ROLES:
        st = STYLE[r]
        ax.plot(df[r], yy, ls='none', marker=st['marker'], color=st['color'], mfc=st['mfc'], mec=st['color'], mew=1.0,
                ms=4, label=r, zorder=3, clip_on=False)
    for i in np.flatnonzero(df.waveform.values[1:] != df.waveform.values[:-1]):
        ax.axhline(i + 0.5, color=AXIS, lw=0.6)
    ax.set_yticks(yy, [f'{w} · {c} at {s:.0f} s · {k}, {q:.0f} dB' for w, c, s, k, q in
                       zip(df.waveform, df.capture, df.start_s, df.condition, df.median_snr_db)], fontsize=5.8)
    ax.invert_yaxis(); ax.grid(axis='y', visible=False); ax.tick_params(axis='y', length=0)
    ax.set(xlim=(0, 1.0), xlabel='accuracy at SNR ≥ 0 dB', ylim=(len(df) - 0.4, -0.6)); ax.xaxis.set_major_formatter(PCT)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.6, handletextpad=0.4)
    save(fig, 'hcro', 'hcro_accuracy_per_capture', df)


# ======================================================================================================================
# InH
# ======================================================================================================================
HELD = CM + ', held-out runs'
INH_STYLE = dict(STYLE, **{HELD: dict(color=ORANGE, ls=DASH, marker='D', mfc=SURFACE)})


def fig_inh(DATA):
    A, Bp = load_inh('A'), load_inh('B')
    # the three roles
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.45), sharey=True)
    for ax, d, t in zip(axes, (A, Bp), ('Package A, training payloads', 'Package B, independent payloads')):
        acc_panel(ax, d, ROLES, rows, t); ax.set_title(t); snr_axis(ax, 'window SINR, dB')
    axes[0].set_ylabel('accuracy'); axes[0].legend(loc='lower right')
    fig.subplots_adjust(wspace=0.08)
    save(fig, 'inh', 'inh_accuracy_vs_sinr', pd.DataFrame(rows))
    # ablation: phase only, measured channels, held-out runs
    names = [BA, RP, CM, HELD]; rows = []
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.45), sharey=True)
    for ax, d, t in zip(axes, (A, Bp), ('Package A, training payloads', 'Package B, independent payloads')):
        acc_panel(ax, d, names, rows, t, INH_STYLE); ax.set_title(t); snr_axis(ax, 'window SINR, dB')
    axes[0].set_ylabel('accuracy'); axes[0].legend(handles=[handle(n, INH_STYLE[n]) for n in names], loc='lower right')
    fig.subplots_adjust(wspace=0.08)
    save(fig, 'inh', 'inh_ablation_accuracy_vs_sinr', pd.DataFrame(rows))
    # per run
    runs = list(INH_SCENARIO); rows = []
    fig, axes = plt.subplots(2, 1, figsize=(W2, 4.1), sharex=True)
    for ax, d, t in zip(axes, (A, Bp), ('Package A', 'Package B')):
        v = {n: [acc(d['y'], d['pred'][n], d['run'] == r) for r in runs] for n in names}
        dots(ax, [f'run {r}\n{INH_SCENARIO[r]}' for r in runs], v, names, INH_STYLE, dodge=0.17)
        ax.set(ylim=(0.4, 1.0), ylabel='accuracy'); ax.yaxis.set_major_formatter(PCT); ax.set_title(t)
        ax.tick_params(axis='x', labelsize=6)
        rows += [dict(package=t[-1], run=r, scenario=INH_SCENARIO_1LINE[r], model=n, accuracy=v[n][i],
                      observations=int((d['run'] == r).sum())) for i, r in enumerate(runs) for n in names]
    axes[0].legend(handles=[handle(n, INH_STYLE[n], line=False) for n in names], loc='lower center', bbox_to_anchor=(0.5, 1.12),
                   ncol=4, columnspacing=1.4, handletextpad=0.2)
    fig.subplots_adjust(hspace=0.3)
    save(fig, 'inh', 'inh_accuracy_per_run', pd.DataFrame(rows))
    # confusion matrices, packages A and B pooled, SINR >= 0 dB
    sets = [d for d in DATA if d['env'] == 'InH']
    y, pred = pooled(sets)
    confusion_set('inh', 'inh_confusion', y, pred, CLASSES32)
    # package A vs package B recall per class under CMAT + AWGN
    ra = recall_per_class(A['y'], A['pred'][CM], 32, A['snr'] >= 0, min_n=50)
    rb = recall_per_class(Bp['y'], Bp['pred'][CM], 32, Bp['snr'] >= 0, min_n=50)
    keep = np.flatnonzero(~np.isnan(ra) & ~np.isnan(rb))
    keep = keep[np.argsort(-(ra[keep] - rb[keep]))]
    fig, ax = plt.subplots(figsize=(W1, 0.15 * len(keep) + 0.75))
    yy = np.arange(len(keep))
    ax.hlines(yy, np.minimum(ra[keep], rb[keep]), np.maximum(ra[keep], rb[keep]), color=GRID, lw=1.4, zorder=1)
    ax.plot(ra[keep], yy, ls='none', marker='o', color=ORANGE, mfc=ORANGE, mec=ORANGE, ms=4.2, label='package A, training payloads', zorder=3)
    ax.plot(rb[keep], yy, ls='none', marker='o', color=ORANGE, mfc=SURFACE, mec=ORANGE, mew=1.1, ms=4.2, label='package B, independent payloads', zorder=3)
    ax.set_yticks(yy, [short(CLASSES32[i]) for i in keep], fontsize=6.5); ax.invert_yaxis()
    ax.grid(axis='y', visible=False); ax.tick_params(axis='y', length=0)
    ax.set(xlim=(0, 1.02), xlabel='CMAT + AWGN recall at SINR ≥ 0 dB', ylim=(len(keep) - 0.4, -0.6))
    ax.xaxis.set_major_formatter(PCT)
    ax.legend(loc='lower center', bbox_to_anchor=(0.35, 1.0), ncol=1, fontsize=6.5)
    save(fig, 'inh', 'inh_recall_package_a_vs_b',
         pd.DataFrame([dict(waveform=CLASSES32[i], recall_package_a=ra[i], recall_package_b=rb[i], drop=ra[i] - rb[i]) for i in keep]))
    # synthetic validation vs real
    res = json.load(open(os.path.join(_res('inh_cmat'), 'results.json')))
    key = {B: 'inh_noaug', BA: 'inh_baseline', RP: 'inh_phase', CM: 'inh_cmat'}
    names4 = [B, BA, RP, CM]
    cats = ['clean', '+ AWGN', '+ channels\n+ AWGN', 'package\nA', 'package\nB']
    vals = {r: [res[key[r]]['val_clean']['acc'], res[key[r]]['val_awgn']['acc'], res[key[r]]['val_cmat']['acc'],
                acc(A['y'], A['pred'][r]), acc(Bp['y'], Bp['pred'][r])] for r in names4}
    fig, ax = plt.subplots(figsize=(W1, 2.45))
    dots(ax, cats, vals, names4, dodge=0.17)
    synthetic_real_axis(ax)
    save(fig, 'inh', 'inh_synthetic_vs_real',
         pd.DataFrame([dict(test=('synthetic validation, ' if i < 3 else 'real captures, ') + c.replace('\n', ' '), model=r, accuracy=v)
                       for r in names4 for i, (c, v) in enumerate(zip(cats, vals[r]))]))
    # channels per run
    idx = library_index('InH'); idx['run'] = idx['run'].astype(str)
    fig, axes = plt.subplots(3, 5, figsize=(W2, 4.0), sharex=True, sharey=True)
    rows = []
    for ax, r in zip(axes.ravel(), runs):
        for pkg, col, ls in (('A', INK2, '-'), ('B', VIOLET, DASH)):
            f = idx[(idx.run == r) & (idx.package == pkg)].file.values[::4]
            H = load_channels('InH', f)
            med = np.median(H, 0)
            ax.fill_between(FREQ_MHZ, np.percentile(H, 10, 0), np.percentile(H, 90, 0), color=col, alpha=0.15, lw=0)
            ax.plot(FREQ_MHZ, med, color=col, lw=0.9, ls=ls)
            rows += [dict(run=r, package=pkg, frequency_offset_mhz=x, median_abs_h_db=v) for x, v in zip(FREQ_MHZ[::8], med[::8])]
        ax.set_title(f'run {r}', fontsize=7.5, pad=10); ax.set(xlim=(-9, 9), ylim=(-16, 8))
        ax.text(0, 1.03, INH_SCENARIO_1LINE[r].replace(' m ', ' m, '), transform=ax.transAxes, fontsize=6, color=INK2, va='bottom')
        ax.set_xticks([-6, 0, 6]); ax.set_yticks([-15, -10, -5, 0, 5])
    for ax in axes.ravel()[len(runs):]:
        ax.set_axis_off()
    axes[1, 0].set_ylabel('|H|, dB'); axes[2, 1].set_xlabel('frequency offset, MHz')
    for ax in axes[1, 3:]:
        ax.tick_params(labelbottom=True)
    fig.legend(handles=[Line2D([], [], color=INK2, lw=0.9, label='package A capture'),
                        Line2D([], [], color=VIOLET, lw=0.9, ls=DASH, label='package B capture'),
                        Patch(facecolor=INK2, alpha=0.15, label='10th to 90th percentile over frames')],
               loc='lower right', bbox_to_anchor=(0.985, 0.13), fontsize=7)
    fig.subplots_adjust(hspace=0.5, wspace=0.1)
    save(fig, 'inh', 'inh_channels_per_run', pd.DataFrame(rows))


# ======================================================================================================================
# POWDER
# ======================================================================================================================
NOCH, OTHER, OWN = 'no measured channels', 'library from another site or campaign', "the campaign's own library or a part of it"
FAMILY_COLOR = {NOCH: BLUE, OTHER: AQUA, OWN: ORANGE}


NODE = lambda link: ' → '.join({'moran': 'Moran', 'ustar': 'USTAR', 'ebc': 'EBC', 'guesthouse': 'Guesthouse'}[n] for n in link.split('->'))


def family_legend(ax_or_fig, **kw):
    ax_or_fig.legend(handles=[Patch(facecolor=c, label=l) for l, c in FAMILY_COLOR.items()], **kw)


def fig_powder(DATA):
    # --- 2026-10-09: emulated six-class set -----------------------------------------------------------------------
    P = load_p1009()
    HC = CM + ', HCRO channels'
    st9 = dict(STYLE, **{HC: dict(color=AQUA, ls='-', marker='D', mfc=AQUA)})
    grid = np.unique(P['em_snr']); rows = []
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.45), sharey=True)
    for ax, (preds, t) in zip(axes, ((P['em_chan'], 'Held-out measured channels + AWGN'), (P['em_awgn'], 'AWGN only'))):
        for name in [B, BA, CM, HC]:
            if name not in preds:
                continue
            a = [acc(P['em_y'], preds[name], P['em_snr'] == s) for s in grid]
            line(ax, grid, a, name, style=st9[name])
            rows += [dict(panel=t, model=name, snr_db=s, accuracy=v, observations=int((P['em_snr'] == s).sum())) for s, v in zip(grid, a)]
        ax.set_title(t); ax.set(xlim=(-10.8, 25.8), ylim=(0, 1.02), xlabel='applied SNR, dB'); ax.set_xticks(grid)
        ax.yaxis.set_major_formatter(PCT)
    axes[0].set_ylabel('accuracy, six classes'); axes[1].legend(handles=[handle(n, st9[n]) for n in [B, BA, CM, HC]], loc='lower right')
    fig.subplots_adjust(wspace=0.08)
    save(fig, 'powder', 'powder1009_emulated_accuracy_vs_snr', pd.DataFrame(rows))

    # --- 2026-10-16: Moran and USTAR transmitters -------------------------------------------------------------------
    T = {'Moran TX': load_p1016('moran'), 'USTAR TX': load_p1016('ustar')}
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.45), sharey=True)
    for ax, (t, d) in zip(axes, T.items()):
        acc_panel(ax, d, ROLES, rows, t); ax.set_title(t); snr_axis(ax, 'window SINR, dB')
    axes[0].set_ylabel('accuracy'); axes[0].legend(loc='lower right')
    fig.subplots_adjust(wspace=0.08)
    save(fig, 'powder', 'powder1016_accuracy_vs_sinr', pd.DataFrame(rows))
    # which channels to train with
    src16 = [(BA, NOCH), (RP, NOCH), (CM + ', InH channels', OTHER),
             (CM, OWN), (CM + ', Moran-link channels', OWN),
             (CM + ', USTAR-link channels', OWN)]
    lab16 = [BA, RP, 'CMAT + AWGN, InH lab channels', 'CMAT + AWGN, all POWDER 10-09 links', 'CMAT + AWGN, Moran-TX links only',
             'CMAT + AWGN, USTAR-TX links only']
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(W2, 1.95), sharey=True)
    for ax, (t, d) in zip(axes, T.items()):
        m = d['snr'] >= 0
        v = [acc(d['y'], d['pred'][n], m) for n, _ in src16]
        hbars(ax, lab16, v, [FAMILY_COLOR[f] for _, f in src16]); ax.set_title(t); ax.set_xlabel('accuracy at SINR ≥ 0 dB')
        rows += [dict(test_set=t, model=l, family=f, accuracy=x, observations=int(m.sum())) for l, (_, f), x in zip(lab16, src16, v)]
    family_legend(fig, loc='lower center', bbox_to_anchor=(0.6, 0.98), ncol=3, columnspacing=1.4, handlelength=1.0)
    fig.subplots_adjust(wspace=0.08)
    save(fig, 'powder', 'powder1016_channel_source', pd.DataFrame(rows))
    # training AWGN range
    LOW = CM + ', AWGN −10 to 30 dB'
    stl = dict(STYLE, **{LOW: dict(color=ORANGE, ls=DASH, marker='D', mfc=SURFACE)})
    edges = np.arange(-20, 10.1, 5.0); rows = []
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.45), sharey=True)
    for ax, (t, d) in zip(axes, T.items()):
        for name in (CM, LOW):
            a, n = acc_bins(d['y'], d['pred'][name], d['snr'], edges)
            line(ax, (edges[:-1] + edges[1:]) / 2, a, name, style=stl[name])
            rows += [dict(panel=t, model=name, snr_bin_db=f'{lo:g} to {hi:g}', accuracy=v, observations=k)
                     for lo, hi, v, k in zip(edges[:-1], edges[1:], a, n)]
        ax.set_title(t); ax.set(xlim=(-20, 10), ylim=(0, 1.02), xlabel='window SINR, dB')
        ax.set_xticks(edges, [f'{e:g}'.replace('-', '−') for e in edges]); ax.yaxis.set_major_formatter(PCT)
    axes[0].set_ylabel('accuracy')
    fig.legend(handles=[handle(CM, label='CMAT + AWGN, training AWGN 0 to 30 dB'),
                        handle(LOW, stl[LOW], 'CMAT + AWGN, training AWGN −10 to 30 dB')],
               loc='lower center', bbox_to_anchor=(0.5, 0.93), ncol=2, columnspacing=1.6, handletextpad=0.5)
    fig.subplots_adjust(wspace=0.08)
    save(fig, 'powder', 'powder1016_training_awgn_range', pd.DataFrame(rows))

    # --- 2026-10-23: three links ----------------------------------------------------------------------------------------
    L = {LINK_LABEL[t]: load_p1023(t) for t in LINK_LABEL}
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.3), sharey=True)
    for ax, (t, d) in zip(axes, L.items()):
        acc_panel(ax, d, ROLES, rows, t); ax.set_title(t); snr_axis(ax, 'window SINR, dB', sparse=True)
    axes[0].set_ylabel('accuracy'); top_legend(fig, ROLES)
    fig.subplots_adjust(wspace=0.08)
    save(fig, 'powder', 'powder1023_accuracy_vs_sinr', pd.DataFrame(rows))
    src23 = [(BA, NOCH), (RP, NOCH), (CM + ', InH channels', OTHER),
             (CM + ', 10-09 channels', OTHER), (CM, OWN),
             (CM + ', X310-link channels', OWN),
             (CM + ', B210-link channels', OWN)]
    lab23 = [BA, RP, 'CMAT + AWGN, InH lab channels', 'CMAT + AWGN, POWDER 10-09 channels', 'CMAT + AWGN, all three 10-23 links',
             'CMAT + AWGN, Moran → USTAR roof only', 'CMAT + AWGN, EBC ↔ Guesthouse only']
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.15), sharey=True)
    for ax, (t, d) in zip(axes, L.items()):
        v = [acc(d['y'], d['pred'][n]) for n, _ in src23]
        hbars(ax, lab23, v, [FAMILY_COLOR[f] for _, f in src23]); ax.set_title(t); ax.set_xlabel('accuracy, all windows')
        rows += [dict(test_set=t, model=l, family=f, accuracy=x, observations=len(d['y'])) for l, (_, f), x in zip(lab23, src23, v)]
    family_legend(fig, loc='lower center', bbox_to_anchor=(0.6, 0.98), ncol=3, columnspacing=1.4, handlelength=1.0)
    fig.subplots_adjust(wspace=0.08)
    save(fig, 'powder', 'powder1023_channel_source', pd.DataFrame(rows))

    # --- 2026-11-07: TX-gain sweep -----------------------------------------------------------------------------------
    S = {t: load_p1107(t) for t in LINK_LABEL}
    gains = {t: np.unique(d['gain']) for t, d in S.items()}
    med = lambda t, g: np.median(S[t]['snr'][S[t]['gain'] == g])
    rows = []
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for t, d in S.items():
        q = np.array([np.percentile(d['snr'][d['gain'] == g], [10, 50, 90]) for g in gains[t]])
        ax.fill_between(gains[t], q[:, 0], q[:, 2], color=LINK_COLOR[t], alpha=0.14, lw=0)
        ax.plot(gains[t], q[:, 1], marker={'x310': 'o', 'ebc_gh': 's', 'gh_ebc': 'D'}[t], color=LINK_COLOR[t],
                mfc=LINK_COLOR[t], mec=SURFACE, mew=0.8, label=LINK_LABEL[t], zorder=3)
        rows += [dict(link=LINK_LABEL[t], tx_gain_db=g, sinr_p10_db=a, sinr_median_db=b, sinr_p90_db=c,
                      observations=int((d['gain'] == g).sum())) for g, (a, b, c) in zip(gains[t], q)]
    ax.set(xlabel='TX gain setting, dB', ylabel='window SINR, dB'); ax.set_xticks(np.arange(40, 76, 5))
    ax.legend(loc='upper left', fontsize=6.5)
    save(fig, 'powder', 'powder1107_sinr_vs_tx_gain', pd.DataFrame(rows))
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.5), sharey=True, gridspec_kw=dict(width_ratios=[8, 5, 4]))
    for ax, (t, d) in zip(axes, S.items()):
        for r in ROLES:
            a = [acc(d['y'], d['pred'][r], d['gain'] == g) for g in gains[t]]
            line(ax, gains[t], a, r)
            rows += [dict(link=LINK_LABEL[t], model=r, tx_gain_db=g, median_sinr_db=med(t, g), accuracy=v,
                          observations=int((d['gain'] == g).sum())) for g, v in zip(gains[t], a)]
        ax.set_xticks(gains[t], [f'{g}\n{med(t, g):.0f}'.replace('-', '−') for g in gains[t]], fontsize=6.5)
        ax.set(title=LINK_LABEL[t], ylim=(0, 1.02), xlim=(gains[t][0] - 2.5, gains[t][-1] + 2.5)); ax.yaxis.set_major_formatter(PCT)
    axes[0].set_ylabel('accuracy'); top_legend(fig, ROLES)
    axes[1].set_xlabel('TX gain setting, dB, over the median window SINR at that gain, dB')
    fig.subplots_adjust(wspace=0.08)
    save(fig, 'powder', 'powder1107_accuracy_vs_tx_gain', pd.DataFrame(rows))
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.3), sharey=True)
    for ax, (t, d) in zip(axes, S.items()):
        acc_panel(ax, d, ROLES, rows, LINK_LABEL[t]); ax.set_title(LINK_LABEL[t]); snr_axis(ax, 'window SINR, dB', sparse=True)
    axes[0].set_ylabel('accuracy'); top_legend(fig, ROLES)
    fig.subplots_adjust(wspace=0.08)
    save(fig, 'powder', 'powder1107_accuracy_vs_sinr', pd.DataFrame(rows))
    # per waveform and gain, X310 link
    d, t = S['x310'], 'x310'; rows = []
    fig, axes = plt.subplots(1, 2, figsize=(W2, 6.3), sharey=True)
    for ax, r in zip(axes, [BA, CM]):
        M = np.full((32, len(gains[t])), np.nan)
        for i in range(32):
            for j, g in enumerate(gains[t]):
                m = (d['y'] == i) & (d['gain'] == g)
                if m.sum() >= 20:
                    M[i, j] = np.mean(d['pred'][r][m] == i)
                rows.append(dict(model=r, waveform=CLASSES32[i], tx_gain_db=g, accuracy=M[i, j], observations=int(m.sum())))
        ax.imshow(M, cmap=SEQ_BLUE, vmin=0, vmax=1, aspect='auto', interpolation='nearest'); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(32):
            for j in range(M.shape[1]):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f'{100 * M[i, j]:.0f}', ha='center', va='center', fontsize=6, color='#ffffff' if M[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(gains[t])), [f'{g}\n{med(t, g):.0f}'.replace('-', '−') for g in gains[t]], fontsize=6.5)
        ax.set_title(r); ax.tick_params(length=0)
    axes[0].set_yticks(range(32), [short(c) for c in CLASSES32], fontsize=6.5)
    fig.supxlabel('TX gain setting, dB, over the median window SINR at that gain, dB', fontsize=8, y=0.035)
    fig.subplots_adjust(wspace=0.04)
    save(fig, 'powder', 'powder1107_accuracy_per_waveform_and_tx_gain', pd.DataFrame(rows))

    # --- pooled confusion matrices: 10-16, 10-23 and 11-07, SINR >= 0 dB ------------------------------------------------
    sets = [d for d in DATA if d['env'] == 'POWDER' and d['in_confusion']]
    y, pred = pooled(sets)
    confusion_set('powder', 'powder_confusion', y, pred, CLASSES32)

    # --- channels per link ----------------------------------------------------------------------------------------------
    idx9 = library_index('POWDER'); links9 = ['moran->ustar', 'moran->ebc', 'moran->guesthouse', 'ustar->moran', 'ustar->ebc']
    fig = plt.figure(figsize=(W2, 3.7))
    gs = fig.add_gridspec(2, 15, hspace=0.75, wspace=0.6)
    rows = []; first = None
    for j, link in enumerate(links9):
        ax = fig.add_subplot(gs[0, 3 * j:3 * j + 3], sharey=first); first = first or ax
        g = idx9[idx9.link == link]
        H = load_channels('POWDER', g.file.values)
        ax.fill_between(FREQ_MHZ, np.percentile(H, 10, 0), np.percentile(H, 90, 0), color=BLUE, alpha=0.18, lw=0)
        ax.plot(FREQ_MHZ, np.median(H, 0), color=BLUE, lw=0.7)
        ax.set_title(NODE(link), fontsize=6.3, pad=2); ax.set(xlim=(-9, 9), ylim=(-25, 9)); ax.set_xticks([-6, 0, 6])
        ax.text(0.04, 0.04, f'{len(g)} estimates', transform=ax.transAxes, fontsize=6, color=INK2)
        rows += [dict(campaign='2026-10-09', link=link, frequency_offset_mhz=x, median_abs_h_db=v) for x, v in zip(FREQ_MHZ[::8], np.median(H, 0)[::8])]
        if j:
            plt.setp(ax.get_yticklabels(), visible=False)
        else:
            ax.set_ylabel('|H|, dB')
    for j, (tag, link) in enumerate(zip(LINK_LABEL, ['moran->ustar_roof', 'ebc->guesthouse', 'guesthouse->ebc'])):
        ax = fig.add_subplot(gs[1, 5 * j:5 * j + 5], sharey=first)
        for lib, camp, ls, a in (('POWDER_1023', '2026-10-23', '-', 1.0), ('POWDER_1107', '2026-11-07', DASH, 1.0)):
            ix = library_index(lib); g = ix[ix.link == link]
            H = load_channels(lib, g.file.values)
            ax.plot(FREQ_MHZ, np.median(H, 0), color=LINK_COLOR[tag] if camp == '2026-10-23' else INK2, lw=0.8, ls=ls)
            rows += [dict(campaign=camp, link=link, frequency_offset_mhz=x, median_abs_h_db=v) for x, v in zip(FREQ_MHZ[::8], np.median(H, 0)[::8])]
        ax.set_title(LINK_LABEL[tag], fontsize=7.5, pad=2); ax.set(xlim=(-9, 9)); ax.set_xticks([-6, -3, 0, 3, 6])
        ax.legend(handles=[Line2D([], [], color=LINK_COLOR[tag], lw=0.9, label='2026-10-23'),
                           Line2D([], [], color=INK2, lw=0.9, ls=DASH, label='2026-11-07')], loc='lower center', ncol=2, fontsize=6.3)
        if j:
            plt.setp(ax.get_yticklabels(), visible=False)
        else:
            ax.set_ylabel('|H|, dB')
        if j == 1:
            ax.set_xlabel('frequency offset, MHz')
    fig.text(0.125, 0.955, '2026-10-09 sounding, dense-deployment B210 nodes: median and 10th to 90th percentile', fontsize=7.5, color=INK2)
    fig.text(0.125, 0.47, '2026-10-23 and 2026-11-07 sounding: median per link', fontsize=7.5, color=INK2)
    save(fig, 'powder', 'powder_channels_per_link', pd.DataFrame(rows))

    # --- 10-23 phase coverage (needs the raw test windows; cached in figure_data) --------------------------------------
    fig_phase_coverage()


def fig_phase_coverage():
    cache = os.path.join(DATA_DIR, 'powder1023_phase_coverage.csv')
    idx = library_index('POWDER_1023')
    cap = idx.groupby(['link', 'capture']).phase_deg.median().reset_index()
    links = {'moran->ustar_roof': 'x310', 'ebc->guesthouse': 'ebc_gh', 'guesthouse->ebc': 'gh_ebc'}
    if os.path.exists(cache):
        ph = pd.read_csv(cache)
    else:
        exp = os.path.join(EXPERIMENTS, 'powder1023_cmat'); sys.path.insert(0, exp)
        from p1023_common import metadata, load_source
        src = metadata().set_index('file').source_waveform
        rng = np.random.default_rng(0); rows = []
        for tag in links.values():
            z = np.load(os.path.join(exp, 'data/REAL', f'{tag}.npz'))
            x, fname, start = z['x'], z['fname'], z['start']
            for i in rng.choice(len(x), 300, replace=False):
                s, fs = load_source(src[fname[i]])
                p, w = int(start[i]), x[i].astype(complex)
                se = s[(p - 4 + np.arange(1024 + 8)) % len(s)]
                h, *_ = np.linalg.lstsq(np.stack([se[8 - k:8 - k + 1024] for k in range(9)], 1), w, rcond=None)
                rows.append(dict(kind='test window', link=tag, phase_deg=float(np.degrees(np.angle(h.sum())))))
        ph = pd.DataFrame(rows)
        ph = pd.concat([ph, pd.DataFrame([dict(kind='sounding capture', link=links[r.link], phase_deg=r.phase_deg) for r in cap.itertuples()])])
        os.makedirs(DATA_DIR, exist_ok=True); ph.to_csv(cache, index=False)
    fig, axes = plt.subplots(3, 1, figsize=(W1, 2.9), sharex=True, sharey=True)
    for ax, tag in zip(axes, LINK_LABEL):
        w = ph[(ph.kind == 'test window') & (ph.link == tag)].phase_deg
        c = ph[(ph.kind == 'sounding capture') & (ph.link == tag)].phase_deg
        ax.hist(w, bins=np.arange(-180, 181, 30), color=LINK_COLOR[tag], alpha=0.35, edgecolor=SURFACE, lw=0.8)
        ax.plot(c, np.full(len(c), 43), ls='none', marker='v', color=LINK_COLOR[tag], mec=SURFACE, mew=0.6, ms=6, clip_on=False, zorder=4)
        ax.set_title(LINK_LABEL[tag], fontsize=7.5, pad=2); ax.set(xlim=(-180, 180), ylim=(0, 46)); ax.set_xticks(range(-180, 181, 60))
        ax.grid(axis='x', visible=False)
    axes[1].set_ylabel('test windows per 30°'); axes[2].set_xlabel('channel phase, degrees')
    axes[0].legend(handles=[Patch(facecolor=INK2, alpha=0.35, label='300 test windows'),
                            Line2D([], [], ls='none', marker='v', color=INK2, ms=5, label='sounding captures')],
                   loc='lower center', bbox_to_anchor=(0.5, 1.22), ncol=2, fontsize=6.5)
    fig.subplots_adjust(hspace=0.42)
    save(fig, 'powder', 'powder1023_phase_coverage', ph)


# ======================================================================================================================
# POWDER, all days combined. The same figure set is drawn for the 32-class models and for the noise-class models.
# ======================================================================================================================
DAY_STYLE = {'10-16': dict(ls=DOT, marker='^', filled=False), '10-23': dict(ls=DASH, marker='s', filled=False),
             '11-07': dict(ls='-', marker='o', filled=True)}
DAY_NOTE = {'10-16': 'both transmitters', '10-23': 'three links', '11-07': 'three links, every TX gain'}
DAY_GREY = {'10-16': '#c3c2b7', '10-23': '#898781', '11-07': '#52514e'}   # days are ordered: one ink ramp, light to dark
NOISE_BLOCK = ('noise', 32, 33)


def powder_day_sets(DATA):
    """The 32-class POWDER test sets as day records: day, label, y, snr, pred and a noise mask (all False here)."""
    return [dict(day=d['campaign'][5:], label=row_label(d).split(' · ')[1], y=d['y'], snr=d['snr'], pred=d['pred'],
                 noise=np.zeros(len(d['y']), bool)) for d in DATA if d['env'] == 'POWDER' and d['family'].startswith('32')]


def pool(recs, mask=None):
    """Concatenate test-set records into one, keeping the observations that mask(record) selects."""
    cat = lambda f: np.concatenate([f(d)[mask(d)] if mask else f(d) for d in recs])
    return dict(y=cat(lambda d: d['y']), snr=cat(lambda d: d['snr']), noise=cat(lambda d: d['noise']),
                pred={r: cat(lambda d: d['pred'][r]) for r in ROLES})


signal_or_noise = lambda d: (d['snr'] >= 0) | d['noise']    # SINR >= 0 dB, plus every noise observation (noise has no SINR)


def role_rows(ax, df, rule_col):
    """One row per entry of df with a marker per role model, rules where df[rule_col] changes; pooled rows in semibold."""
    yy = np.arange(len(df))
    ax.hlines(yy, df[ROLES].min(axis=1), df[ROLES].max(axis=1), color=GRID, lw=1.4, zorder=1)
    for r in ROLES:
        st = STYLE[r]
        ax.plot(df[r], yy, ls='none', marker=st['marker'], color=st['color'], mfc=st['mfc'], mec=st['color'], mew=1.1,
                label=r, zorder=3, clip_on=False)
    for i in np.flatnonzero(df[rule_col].values[1:] != df[rule_col].values[:-1]):
        ax.axhline(i + 0.5, color=AXIS, lw=0.6)
    ax.set_yticks(yy, df.row); ax.grid(axis='y', visible=False); ax.tick_params(axis='y', length=0)
    if 'kind' in df:
        for lbl, kind in zip(ax.get_yticklabels(), df.kind):
            if 'pooled' in kind:
                lbl.set_fontweight('semibold'); lbl.set_color(INK)
    ax.set(xlim=(0, 1.0), ylim=(len(df) - 0.4, -0.6)); ax.xaxis.set_major_formatter(PCT)


def fig_all_days_accuracy(recs, group, pre):
    days = list(dict.fromkeys(d['day'] for d in recs))
    byday = {dy: pool([d for d in recs if d['day'] == dy]) for dy in days}
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.45), sharey=True)
    acc_panel(axes[0], pool(recs), ROLES, rows, 'all days pooled')
    axes[0].set_title('All days pooled'); snr_axis(axes[0], 'window SINR, dB')
    axes[0].set_ylabel('waveform accuracy' if any(d['noise'].any() for d in recs) else 'accuracy')
    axes[0].legend(loc='lower right')
    for r in (BA, CM):
        c = STYLE[r]['color']
        for dy in days:
            a, n = acc_bins(byday[dy]['y'], byday[dy]['pred'][r], byday[dy]['snr'])
            ds = DAY_STYLE[dy]
            axes[1].plot(CENTERS, a, ls=ds['ls'], marker=ds['marker'], color=c, mfc=c if ds['filled'] else SURFACE, mec=c,
                         mew=1.1, lw=1.3, clip_on=False, zorder=3)
            rows += [dict(panel=f'2026-{dy}', model=r, snr_bin_db=f'{lo:g} to {hi:g}', accuracy=v, observations=k)
                     for lo, hi, v, k in zip(EDGES[:-1], EDGES[1:], a, n)]
    axes[1].set_title('By day'); snr_axis(axes[1], 'window SINR, dB')
    key = [Line2D([], [], color=STYLE[r]['color'], lw=1.5, label=r) for r in (BA, CM)] + \
          [Line2D([], [], ls=DAY_STYLE[dy]['ls'], marker=DAY_STYLE[dy]['marker'], color=INK2,
                  mfc=INK2 if DAY_STYLE[dy]['filled'] else SURFACE, mec=INK2, mew=1.0, lw=1.2, label=f'2026-{dy}') for dy in days]
    axes[1].legend(handles=key, loc='lower right', fontsize=6.5)
    fig.subplots_adjust(wspace=0.08)
    save(fig, group, pre + 'powder_all_days_accuracy_vs_sinr', pd.DataFrame(rows))


def fig_all_days_by_set(recs, group, pre, six=None):
    """Accuracy at SNR >= 0 dB per test set, per day and over all days. six: the six-class 10-09 sets, shown apart."""
    days = list(dict.fromkeys(d['day'] for d in recs))
    rows = []

    def add(label, kind, d, day):
        m = d['snr'] >= 0
        rows.append(dict(row=label, kind=kind, day=day, observations_snr_ge_0=int(m.sum()),
                         **{r: acc(d['y'], d['pred'][r], m) for r in ROLES}))
    for s in six or []:
        add(s['label'], 'six-class test set', s, '10-09')
    for dy in days:
        ds = [d for d in recs if d['day'] == dy]
        for d in ds:
            add(f"{dy} · {d['label']}", 'test set', d, dy)
        add(f'{dy} · {DAY_NOTE[dy]} pooled', 'day pooled', pool(ds), dy)
    add(f'All days pooled, {days[0]} to {days[-1]}', 'all days pooled', pool(recs), 'all')
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(W2, 0.215 * len(df) + 0.75))
    role_rows(ax, df, 'day')
    ax.set_xlabel('accuracy at SNR ≥ 0 dB' if six else 'waveform accuracy at SINR ≥ 0 dB')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.6, handletextpad=0.4)
    save(fig, group, pre + 'powder_all_days_accuracy_by_test_set', df)


def fig_recall_rows(P, classes, group, name, xlabel):
    """Recall per class at SINR >= 0 dB (noise observations all kept), one row per class, a marker per role model."""
    k = len(classes); m = signal_or_noise(P)
    rec = {r: recall_per_class(P['y'], P['pred'][r], k, m, min_n=50) for r in ROLES}
    df = pd.DataFrame(dict(row=[short(c) for c in classes], waveform=classes,
                           family=[next(n for n, lo, hi in FAMILY + [NOISE_BLOCK] if lo <= i < hi) for i in range(k)],
                           observations=[int((m & (P['y'] == i)).sum()) for i in range(k)], **rec))
    fig, ax = plt.subplots(figsize=(W1, 0.152 * k + 0.85))
    role_rows(ax, df, 'family')
    ax.tick_params(axis='y', labelsize=6.5); ax.set(xlim=(0, 1.02), xlabel=xlabel)
    fig.legend(handles=[handle(r, line=False) for r in ROLES], loc='lower center', bbox_to_anchor=(0.5, 0.9), ncol=3,
               columnspacing=0.9, handletextpad=0.1, fontsize=6.5)
    save(fig, group, name, df.drop(columns='row'))


def per_waveform_grid(P, group, name, label):
    """Accuracy vs SINR per waveform for one pooled record (bins with at least 20 observations of the waveform)."""
    rows = []
    fig, axes = plt.subplots(8, 4, figsize=(W2, 9.3), sharex=True, sharey=True)
    for i, (ax, c) in enumerate(zip(axes.ravel(), CLASSES32)):
        mi = P['y'] == i
        for r in ROLES:
            a, n = acc_bins(P['y'][mi], P['pred'][r][mi], P['snr'][mi], min_n=20)
            st = STYLE[r]
            ax.plot(CENTERS, a, ls=st['ls'], marker=st['marker'], color=st['color'], mfc=st['mfc'], mec=st['color'],
                    ms=3.2, mew=0.9, lw=1.2, zorder=3)
            rows += [dict(waveform=c, model=r, snr_bin_db=f'{lo:g} to {hi:g}', accuracy=v, observations=k)
                     for lo, hi, v, k in zip(EDGES[:-1], EDGES[1:], a, n)]
        ax.set_title(short(c), fontsize=7.5, pad=2)
        ax.set(ylim=(0, 1.04), xlim=(-10, 25)); ax.set_xticks([-10, 0, 10, 20]); ax.set_yticks([0, 0.5, 1.0])
        ax.yaxis.set_major_formatter(PCT); ax.tick_params(labelsize=6.5)
    for ax in axes[-1]:
        ax.set_xlabel('SINR, dB', fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel('accuracy', fontsize=7.5)
    fig.legend(handles=[handle(r, label=f'{r}, {label}', ms=4) for r in ROLES], loc='lower center', bbox_to_anchor=(0.5, 0.985),
               ncol=3, fontsize=7, columnspacing=1.6)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.975, bottom=0.045, hspace=0.42, wspace=0.12)
    save(fig, group, name, pd.DataFrame(rows))


def fig_all_days_windows(recs, group, pre):
    """Signal observations per SINR bin, stacked by day: which day carries each part of the pooled curves."""
    edges = np.arange(-25, 30.1, 5.0); days = list(dict.fromkeys(d['day'] for d in recs))
    cnt = {dy: np.histogram(np.clip(np.concatenate([d['snr'][~d['noise']] for d in recs if d['day'] == dy]),
                                    edges[0], edges[-1] - 1e-6), edges)[0] for dy in days}
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    bottom = np.zeros(len(edges) - 1)
    for dy in days:
        ax.bar(edges[:-1] + 2.5, cnt[dy] / 1e3, width=4.3, bottom=bottom, color=DAY_GREY[dy], edgecolor=SURFACE, linewidth=0.8,
               label=f'2026-{dy}', zorder=3)
        bottom += cnt[dy] / 1e3
    ax.axvline(0, color=INK2, lw=0.7, ls=DASH, zorder=4)
    ax.text(0.6, bottom.max() * 1.02, 'SINR ≥ 0 dB', fontsize=6.5, color=INK2, va='bottom', ha='left')
    ax.set(xlim=(-25, 30), xlabel='window SINR, dB', ylabel='observations, thousands', ylim=(0, bottom.max() * 1.14))
    ax.set_xticks(edges[::2], [f'{e:g}'.replace('-', '−') for e in edges[::2]]); ax.grid(axis='x', visible=False)
    ax.legend(loc='upper right', fontsize=6.5, handlelength=1.0)
    save(fig, group, pre + 'powder_all_days_observations_per_sinr_bin',
         pd.DataFrame([dict(day=f'2026-{dy}', sinr_bin_db=f'{lo:g} to {hi:g}', observations=int(c))
                       for dy in days for lo, hi, c in zip(edges[:-1], edges[1:], cnt[dy])]))


def all_days_set(recs, classes, group, pre, six=None, windows=True):
    fig_all_days_accuracy(recs, group, pre)
    fig_all_days_by_set(recs, group, pre, six)
    P = pool(recs, signal_or_noise)
    note = (lambda r: f"signal {acc(P['y'], P['pred'][r], ~P['noise']):.1%}, noise {acc(P['y'], P['pred'][r], P['noise']):.1%}") \
        if P['noise'].any() else None
    confusion_set(group, pre + 'powder_all_days_confusion', P['y'], P['pred'], classes, note=note)
    fig_recall_rows(P, classes, group, pre + 'powder_all_days_recall_per_waveform', 'recall at SINR ≥ 0 dB, all days pooled')
    per_waveform_grid(pool(recs), group, pre + 'powder_all_days_per_waveform_accuracy_vs_sinr', 'all POWDER days pooled')
    if windows:
        fig_all_days_windows(recs, group, pre)


def fig_powder_all_days(DATA):
    six = [dict(label=row_label(d)[len('POWDER '):], y=d['y'], snr=d['snr'], pred=d['pred'])
           for d in DATA if d['env'] == 'POWDER' and d['campaign'] == '2026-10-09']
    all_days_set(powder_day_sets(DATA), CLASSES32, 'powder/all_days', '', six)


# ======================================================================================================================
# Noise-class models: the 32 waveform classes plus noise (experiments/noise_class), figures/with_noise_class/
# ======================================================================================================================
NZG = 'with_noise_class'
nz_label = lambda d: f"{NZ_NAME[d['env']]} · {NZ_TAG[d['tag']]}"
NOISE_NOTE = lambda P: (lambda r: f"signal {acc(P['y'], P['pred'][r], ~P['noise']):.1%}, "
                                  f"noise {acc(P['y'], P['pred'][r], P['noise']):.1%}")


def called_noise_bins(d, r, nz=NZ, min_n=200):
    """Share of signal observations that model r calls noise, per SNR bin."""
    s = ~d['noise']
    return acc_bins(np.full(int(s.sum()), nz), d['pred'][r][s], d['snr'][s], min_n=min_n)


def hcro_noise_record():
    h = load_hcro('noise')
    nz = h['classes'].index('noise')
    return dict(h, noise=h['y'] == nz, nz=nz)


def fig_nz_cross(S):
    g = f'{NZG}/cross_environment'
    H = hcro_noise_record()
    sets = [dict(row='HCRO · noise-class variant', environment='HCRO', d=H, nz=H['nz'])] + \
           [dict(row=nz_label(d), environment=NZ_NAME[d['env']], d=d, nz=NZ) for d in S]
    # waveform accuracy and noise detection per test set. Noise observations come from the noise windows and, in the
    # 32-class family, from the transmitter-silent observations of signal windows (labels are per observation)
    rows = []
    for s in sets:
        d, nz = s['d'], s['nz']
        ge0, sig = d['snr'] >= 0, ~d['noise']
        cut, sil = d.get('cut', d['noise']), d.get('silent', np.zeros(len(d['y']), bool))
        for r in ROLES:
            p = d['pred'][r]
            rows.append(dict(row=s['row'], environment=s['environment'], model=r, accuracy_snr_ge_0=acc(d['y'], p, ge0),
                             noise_called_noise=float(np.mean(p[d['noise']] == nz)),
                             signal_called_noise_snr_ge_0=float(np.mean(p[ge0] == nz)),
                             signal_called_noise_all=float(np.mean(p[sig] == nz)),
                             signal_observations_snr_ge_0=int(ge0.sum()), noise_observations=int(d['noise'].sum()),
                             noise_window_observations=int(cut.sum()), noise_windows_called_noise=float(np.mean(p[cut] == nz)),
                             silent_observations=int(sil.sum()),
                             silent_called_noise=float(np.mean(p[sil] == nz)) if sil.any() else np.nan))
    long = pd.DataFrame(rows)
    wide = lambda col: long.pivot(index='row', columns='model', values=col).loc[[s['row'] for s in sets], ROLES] \
        .reset_index().assign(environment=[s['environment'] for s in sets])
    df = wide('accuracy_snr_ge_0')
    fig, ax = plt.subplots(figsize=(W2, 0.215 * len(df) + 0.75))
    role_rows(ax, df, 'environment'); ax.set_xlabel('waveform accuracy at SNR ≥ 0 dB')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.6, handletextpad=0.4)
    save(fig, g, 'nz_accuracy_by_test_set', long)
    fig, axes = plt.subplots(1, 2, figsize=(W2, 0.215 * len(df) + 0.75), sharey=True)
    for ax, col, xl in ((axes[0], 'noise_called_noise', 'noise observations called noise'),
                        (axes[1], 'signal_called_noise_snr_ge_0', 'signal observations at SNR ≥ 0 dB called noise')):
        role_rows(ax, wide(col), 'environment'); ax.set_xlabel(xl)
    hi = long.signal_called_noise_snr_ge_0.max()
    axes[1].set_xlim(0, max(0.1, np.ceil(hi / 0.05) * 0.05))
    fig.legend(handles=[handle(r, line=False) for r in ROLES], loc='lower center', bbox_to_anchor=(0.6, 0.9), ncol=3,
               columnspacing=1.6, handletextpad=0.4)
    fig.subplots_adjust(wspace=0.14)
    save(fig, g, 'nz_noise_detection_by_test_set', long)

    # does the extra class cost waveform accuracy? 32-class against 33-class models on the same signal observations
    # (the transmitter is on in all of them: a silent observation is noise, which a 32-class model cannot answer)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(W2, 0.215 * len(S) + 0.95), sharey=True)
    yy = np.arange(len(S))
    for ax, r in zip(axes, ROLES):
        c = STYLE[r]['color']
        a32 = np.array([acc(d['y'], d['pred32'][r], d['snr'] >= 0) for d in S])
        a33 = np.array([acc(d['y'], d['pred'][r], d['snr'] >= 0) for d in S])
        ax.hlines(yy, np.minimum(a32, a33), np.maximum(a32, a33), color=GRID, lw=1.4, zorder=1)
        ax.plot(a32, yy, ls='none', marker='o', color=c, mfc=SURFACE, mec=c, mew=1.1, zorder=3)
        ax.plot(a33, yy, ls='none', marker='o', color=c, mfc=c, mec=c, mew=1.1, ms=3.4, zorder=4)
        for y, u, v in zip(yy, a32, a33):
            ax.text(1.02, y, points(v - u), transform=ax.get_yaxis_transform(), fontsize=6.3,
                    color=INK2, va='center', ha='left')
        ax.set_title(r); ax.set(xlim=(0, 1.0), ylim=(len(S) - 0.4, -0.6), xlabel='accuracy at SINR ≥ 0 dB')
        ax.xaxis.set_major_formatter(PCT); ax.grid(axis='y', visible=False); ax.tick_params(axis='y', length=0)
        for i in (2, 4, 7):
            ax.axhline(i - 0.5, color=AXIS, lw=0.6)
        rows += [dict(test_set=nz_label(d), model=r, accuracy_32_classes=u, accuracy_33_classes=v, change_points=100 * (v - u),
                      observations=int((d['snr'] >= 0).sum())) for d, u, v in zip(S, a32, a33)]
    axes[0].set_yticks(yy, [nz_label(d) for d in S])
    fig.legend(handles=[Line2D([], [], ls='none', marker='o', color=INK2, mfc=SURFACE, mec=INK2, mew=1.1, label='32 classes'),
                        Line2D([], [], ls='none', marker='o', color=INK2, mfc=INK2, ms=3.4, label='33 classes, with noise'),
                        Line2D([], [], ls='none', marker='', label='number at the right of a row: change in points')],
               loc='lower center', bbox_to_anchor=(0.6, 0.93), ncol=3, columnspacing=1.6, handletextpad=0.3)
    fig.subplots_adjust(wspace=0.2)
    save(fig, g, 'nz_effect_of_noise_class', pd.DataFrame(rows))

    # where the models start to call a signal noise
    inh = pool([d for d in S if d['env'] == 'inh']); pw = pool([d for d in S if d['env'] != 'inh'])
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.3), sharey=True)
    for ax, (t, d, nz, xl) in zip(axes, (('HCRO', H, H['nz'], 'wideband SNR, dB'), ('InH, packages A and B', inh, NZ, 'window SINR, dB'),
                                         ('POWDER, all days', pw, NZ, 'window SINR, dB'))):
        for r in ROLES:
            a, n = called_noise_bins(d, r, nz)
            line(ax, CENTERS, a, r)
            rows += [dict(panel=t, model=r, snr_bin_db=f'{lo:g} to {hi:g}', share_called_noise=v, observations=k)
                     for lo, hi, v, k in zip(EDGES[:-1], EDGES[1:], a, n)]
        ax.set_title(t); snr_axis(ax, xl, sparse=True)
    axes[0].set_ylabel('signal observations called noise'); top_legend(fig, ROLES)
    fig.subplots_adjust(wspace=0.08)
    save(fig, g, 'nz_signal_called_noise_vs_snr', pd.DataFrame(rows))

    # what the 32-class models make of noise: they have to name a waveform
    groups = [('InH', [d for d in S if d['env'] == 'inh']), ('POWDER 10-16', [d for d in S if d['env'] == 'p1016']),
              ('POWDER 10-23', [d for d in S if d['env'] == 'p1023']), ('POWDER 11-07', [d for d in S if d['env'] == 'p1107'])]
    M = np.zeros((32, len(groups) * 3)); rows = []
    for gi, (gname, ds) in enumerate(groups):
        for ri, r in enumerate(ROLES):
            p = np.concatenate([d['pred32'][r][d['noise']] for d in ds])
            M[:, 3 * gi + ri] = np.bincount(p, minlength=32) / len(p)
            rows += [dict(test_sets=gname, model=r, called=c, share=v, noise_observations=len(p)) for c, v in zip(CLASSES32, M[:, 3 * gi + ri])]
    keep = np.flatnonzero(M.max(1) >= 0.03)
    keep = keep[np.argsort(-M[keep].mean(1))]
    T = np.vstack([M[keep], 1 - M[keep].sum(0)])
    fig, ax = plt.subplots(figsize=(W2, 0.2 * len(T) + 1.0))
    ax.imshow(T, cmap=SEQ_BLUE, vmin=0, vmax=1, aspect='auto', interpolation='nearest'); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            ax.text(j, i, f'{100 * T[i, j]:.0f}', ha='center', va='center', fontsize=6.3, color='#ffffff' if T[i, j] > 0.55 else INK)
    for gi in range(1, len(groups)):
        ax.axvline(3 * gi - 0.5, color=SURFACE, lw=2.5)
    ax.axhline(len(keep) - 0.5, color=SURFACE, lw=1.5)
    ax.set_yticks(range(len(T)), [short(CLASSES32[i]) for i in keep] + ['any other waveform'], fontsize=6.5)
    ax.set_xticks(range(T.shape[1]), ['Baseline', 'Baseline\n+ AWGN', 'CMAT\n+ AWGN'] * len(groups), fontsize=5.8)
    ax.tick_params(length=0); ax.xaxis.tick_top()
    for gi, (gname, _) in enumerate(groups):
        ax.text(3 * gi + 1, -1.75, gname, ha='center', va='bottom', fontsize=7.5, fontweight='semibold')
    ax.text(-0.62, -1.75, '% of noise observations', ha='right', va='bottom', fontsize=6.5, color=INK2)
    save(fig, g, 'nz_what_32_class_models_call_noise', pd.DataFrame(rows))
    fig_silent_observations(S, g)
    fig_noise_spectra()


def silent_classes(S, min_share=0.01):
    """Waveforms whose windows at SINR >= 0 dB give transmitter-silent observations (at least min_share of their
    observations), most silent first. Returns the class indices and the share per class."""
    yw = np.concatenate([d['y_window'] for d in S]); ge0 = np.concatenate([d['snr_window'] >= 0 for d in S])
    sil = np.concatenate([d['silent'] for d in S])
    share = np.array([sil[ge0 & (yw == i)].mean() if (ge0 & (yw == i)).any() else 0.0 for i in range(32)])
    keep = np.flatnonzero(share >= min_share)
    return keep[np.argsort(-share[keep])], share


def fig_silent_observations(S, g):
    """Transmitter-silent observations of signal windows: what the models call them, and why they are labelled noise.

    A window gives two observations of 544 samples. In a low-duty waveform one of them can lie in a pulse gap, so it
    holds noise. Left: what the 32-class and the 33-class models call these observations. Right: recall of the low-duty
    classes when every observation carries its window's label, and when the silent ones are labelled noise."""
    cat = lambda f: np.concatenate([f(d) for d in S])
    yw, sil, ge0 = cat(lambda d: d['y_window']), cat(lambda d: d['silent']), cat(lambda d: d['snr_window'] >= 0)
    p33 = {r: cat(lambda d: d['pred'][r]) for r in ROLES}; p32 = {r: cat(lambda d: d['pred32'][r]) for r in ROLES}
    # left: what a transmitter-silent observation is called
    cols = [(k, r) for k in (32, 33) for r in ROLES]
    M = np.stack([np.bincount((p32 if k == 32 else p33)[r][sil], minlength=33) / sil.sum() for k, r in cols], 1)
    rows = [dict(panel='called', classes=k, model=r, called=c, share=v, silent_observations=int(sil.sum()))
            for j, (k, r) in enumerate(cols) for c, v in zip(CLASSES33, M[:, j])]
    keep = np.flatnonzero(M.max(1) >= 0.03)
    keep = keep[np.argsort(-M[keep].max(1))]
    T = np.vstack([M[keep], 1 - M[keep].sum(0)])
    cls, share = silent_classes(S)
    fig = plt.figure(figsize=(W2, 0.2 * max(len(T), 2 * len(cls)) + 1.15))
    ax, bx = fig.add_axes([0.12, 0.14, 0.4, 0.66]), fig.add_axes([0.765, 0.14, 0.195, 0.66])
    ax.imshow(T, cmap=SEQ_BLUE, vmin=0, vmax=1, aspect='auto', interpolation='nearest'); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            ax.text(j, i, f'{100 * T[i, j]:.0f}', ha='center', va='center', fontsize=6.3, color='#ffffff' if T[i, j] > 0.55 else INK)
    ax.axvline(2.5, color=SURFACE, lw=2.5); ax.axhline(len(keep) - 0.5, color=SURFACE, lw=1.5)
    ax.set_yticks(range(len(T)), [short(CLASSES33[i]) for i in keep] + ['any other class'], fontsize=6.5)
    ax.set_xticks(range(6), ['Baseline', 'Baseline\n+ AWGN', 'CMAT\n+ AWGN'] * 2, fontsize=5.8)
    ax.tick_params(length=0); ax.xaxis.tick_top()
    for j, t in ((1, '32 classes'), (4, '33 classes, with noise')):
        ax.text(j, -1.75, t, ha='center', va='bottom', fontsize=7.5, fontweight='semibold')
    ax.set_xlabel(f'% of the {int(sil.sum()):,} transmitter-silent observations')
    # right: recall of the low-duty classes under the two ways of labelling their observations
    c = STYLE[CM]['color']; yy, labels = [], []
    for k, i in enumerate(cls):
        m = ge0 & (yw == i)
        for j, (mm, lab, how) in enumerate(((m, f'{short(CLASSES33[i])}, window labels', 'window labels'),
                                            (m & ~sil, 'observation labels', 'observation labels'))):
            u, v = float(np.mean(p32[CM][mm] == i)), float(np.mean(p33[CM][mm] == i))
            pos = 2.4 * k + j; yy.append(pos); labels.append(lab)
            bx.hlines(pos, min(u, v), max(u, v), color=GRID, lw=1.4, zorder=1)
            bx.plot(u, pos, ls='none', marker='o', color=c, mfc=SURFACE, mec=c, mew=1.1, zorder=3)
            bx.plot(v, pos, ls='none', marker='o', color=c, mfc=c, mec=c, mew=1.1, ms=3.4, zorder=4)
            bx.text(1.02, pos, points(v - u), transform=bx.get_yaxis_transform(), fontsize=6.3, color=INK2,
                    va='center', ha='left')
            rows.append(dict(panel='recall', classes=33, model=CM, called=CLASSES33[i], labels=how,
                             n=int(mm.sum()), recall_32_classes=u, recall_33_classes=v, silent_share=float(share[i])))
    bx.set_yticks(yy, labels, fontsize=6.5); bx.grid(axis='y', visible=False); bx.tick_params(axis='y', length=0)
    bx.set(xlim=(0.5, 1.0), ylim=(max(yy) + 0.7, -0.9), xlabel='CMAT + AWGN recall at SINR ≥ 0 dB'); bx.xaxis.set_major_formatter(PCT)
    bx.legend(handles=[Line2D([], [], ls='none', marker='o', color=c, mfc=SURFACE, mec=c, mew=1.1, label='32 classes'),
                       Line2D([], [], ls='none', marker='o', color=c, mfc=c, ms=3.4, label='33 classes, with noise')],
              loc='lower center', bbox_to_anchor=(0.2, 1.0), ncol=2, columnspacing=1.6, handletextpad=0.3)
    save(fig, g, 'nz_transmitter_silent_observations', pd.DataFrame(rows))


def fig_noise_spectra():
    """Average spectrum of the noise test windows per receiver and native sample rate (cached in figure_data)."""
    cache = os.path.join(DATA_DIR, 'nz_noise_spectra.csv')
    panels = [('InH · N320 at 915 MHz', [('inh', 'A'), ('inh', 'B')]),
              ('POWDER 10-16 · B210 at 3375 MHz', [('p1016', 'moran'), ('p1016', 'ustar')]),
              ('POWDER 10-23, 11-07 · X310 roof at 3383 MHz', [('p1023', 'x310'), ('p1107', 'x310')]),
              ('POWDER 10-23, 11-07 · B210 at 3383 MHz', [('p1023', 'ebc_gh'), ('p1023', 'gh_ebc'), ('p1107', 'ebc_gh'), ('p1107', 'gh_ebc')])]
    rates = [3.84e6, 15.36e6, 30.72e6, 40e6]
    if os.path.exists(cache):
        df = pd.read_csv(cache)
    else:
        rows = []
        for title, keys in panels:
            z = [np.load(os.path.join(EXPERIMENTS, 'noise_class', 'data', 'REAL', f'noise_{e}_{t}.npz')) for e, t in keys]
            x = np.concatenate([v['x'] for v in z]).astype(np.complex128); fs = np.concatenate([v['fs'] for v in z])
            for rate in rates:
                w = x[fs == rate]
                if len(w) < 20:
                    continue
                w = w / np.sqrt(np.mean(np.abs(w) ** 2, 1, keepdims=True))
                P = np.fft.fftshift(np.mean(np.abs(np.fft.fft(w, axis=1)) ** 2, 0)).reshape(256, 4).mean(1)   # 256 points
                f = (np.arange(256) - 128 + 0.5) * rate / 256 / 1e6
                rows += [dict(receiver=title, sample_rate_msps=rate / 1e6, windows=len(w), frequency_offset_mhz=a,
                              psd_db=10 * np.log10(b / np.median(P))) for a, b in zip(f, P)]
        df = pd.DataFrame(rows)
    ramp = {3.84: '#86b6ef', 15.36: '#3987e5', 30.72: '#1c5cab', 40.0: '#0d366b'}   # sample rate is ordered: one hue, light to dark
    fig, axes = plt.subplots(1, 4, figsize=(W2, 2.15), sharey=True)
    for ax, (title, _) in zip(axes, panels):
        for rate, gdf in df[df.receiver == title].groupby('sample_rate_msps'):
            ax.plot(gdf.frequency_offset_mhz, gdf.psd_db, color=ramp[rate], lw=0.9)
        head, sub = title.split(' · ')
        ax.set_title(head, fontsize=7.5, pad=13); ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=6, color=INK2, va='bottom')
        ax.set(xlim=(-20, 20), ylim=(-12, 15)); ax.set_xticks([-15, 0, 15])
    axes[0].set_ylabel('noise density, dB')
    fig.supxlabel('frequency offset from the carrier, MHz', fontsize=8, y=-0.04)
    fig.legend(handles=[Line2D([], [], color=c, lw=1.2, label=f'{r:g} MS/s windows') for r, c in ramp.items()], loc='lower center',
               bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=1.6, handlelength=1.4)
    fig.subplots_adjust(wspace=0.08)
    save(fig, f'{NZG}/cross_environment', 'nz_noise_spectra', df)


def fig_nz_hcro():
    g = f'{NZG}/hcro'
    H = hcro_noise_record()
    rows = []
    fig, ax = plt.subplots(figsize=(W1, 2.45))
    acc_panel(ax, H, ROLES, rows, 'noise class in place of OFDM'); snr_axis(ax, 'wideband SNR, dB')
    ax.set_ylabel('waveform accuracy'); ax.legend(loc='lower right')
    save(fig, g, 'nz_hcro_accuracy_vs_snr', pd.DataFrame(rows))
    P = pool([H], signal_or_noise)
    confusion_set(g, 'nz_hcro_confusion', P['y'], P['pred'], H['classes'], note=NOISE_NOTE(P))
    k = len(H['classes']); m = signal_or_noise(H)
    rec = {r: recall_per_class(H['y'], H['pred'][r], k, m) for r in ROLES}
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    dots(ax, [short(c) for c in H['classes']], rec, ROLES)
    ax.set(ylim=(0, 1.02), ylabel='recall at SNR ≥ 0 dB'); ax.yaxis.set_major_formatter(PCT)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0, handletextpad=0.3)
    save(fig, g, 'nz_hcro_recall_per_class',
         pd.DataFrame([dict(waveform=c, model=r, recall=rec[r][i], observations=int((m & (H['y'] == i)).sum()))
                       for i, c in enumerate(H['classes']) for r in ROLES]))


def fig_nz_inh(S):
    g = f'{NZG}/inh'
    A, Bp = (next(d for d in S if d['env'] == 'inh' and d['tag'] == t) for t in 'AB')
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.45), sharey=True)
    for ax, d, t in zip(axes, (A, Bp), ('Package A, training payloads', 'Package B, independent payloads')):
        acc_panel(ax, d, ROLES, rows, t); ax.set_title(t); snr_axis(ax, 'window SINR, dB')
    axes[0].set_ylabel('waveform accuracy'); axes[0].legend(loc='lower right')
    fig.subplots_adjust(wspace=0.08)
    save(fig, g, 'nz_inh_accuracy_vs_sinr', pd.DataFrame(rows))
    # confusion matrices, packages A and B pooled: SINR >= 0 dB plus every noise observation
    P = pool([A, Bp], signal_or_noise)
    confusion_set(g, 'nz_inh_confusion', P['y'], P['pred'], CLASSES33, note=NOISE_NOTE(P))
    # per run: waveform accuracy over the signal observations, and noise recall over the run's noise observations
    runs = list(INH_SCENARIO); rows = []
    per_run = {t: {r: [acc(d['y'], d['pred'][r], (d['run'] == q) & ~d['noise']) for q in runs] for r in ROLES}
               for d, t in ((A, 'Package A'), (Bp, 'Package B'))}
    floor = min(0.4, np.floor(10 * min(min(x) for v in per_run.values() for x in v.values())) / 10)
    fig, axes = plt.subplots(2, 1, figsize=(W2, 4.1), sharex=True)
    for ax, d, t in zip(axes, (A, Bp), ('Package A', 'Package B')):
        v = per_run[t]
        dots(ax, [f'run {q}\n{INH_SCENARIO[q]}' for q in runs], v, ROLES, dodge=0.2)
        ax.set(ylim=(floor, 1.0), ylabel='waveform accuracy'); ax.yaxis.set_major_formatter(PCT); ax.set_title(t)
        ax.tick_params(axis='x', labelsize=6)
        rows += [dict(package=t[-1], run=q, scenario=INH_SCENARIO_1LINE[q], model=r, waveform_accuracy=v[r][i],
                      noise_called_noise=acc(d['y'], d['pred'][r], (d['run'] == q) & d['noise']),
                      signal_observations=int(((d['run'] == q) & ~d['noise']).sum()),
                      noise_observations=int(((d['run'] == q) & d['noise']).sum())) for i, q in enumerate(runs) for r in ROLES]
    axes[0].legend(handles=[handle(r, line=False) for r in ROLES], loc='lower center', bbox_to_anchor=(0.5, 1.12), ncol=3,
                   columnspacing=1.4, handletextpad=0.2)
    fig.subplots_adjust(hspace=0.3)
    save(fig, g, 'nz_inh_accuracy_per_run', pd.DataFrame(rows))
    # package A against package B, recall per class under CMAT + AWGN (noise: every noise observation)
    ra = recall_per_class(A['y'], A['pred'][CM], 33, signal_or_noise(A), min_n=50)
    rb = recall_per_class(Bp['y'], Bp['pred'][CM], 33, signal_or_noise(Bp), min_n=50)
    keep = np.flatnonzero(~np.isnan(ra) & ~np.isnan(rb))
    keep = keep[np.argsort(-(ra[keep] - rb[keep]))]
    fig, ax = plt.subplots(figsize=(W1, 0.15 * len(keep) + 0.75))
    yy = np.arange(len(keep))
    ax.hlines(yy, np.minimum(ra[keep], rb[keep]), np.maximum(ra[keep], rb[keep]), color=GRID, lw=1.4, zorder=1)
    ax.plot(ra[keep], yy, ls='none', marker='o', color=ORANGE, mfc=ORANGE, mec=ORANGE, ms=4.2, label='package A, training payloads', zorder=3)
    ax.plot(rb[keep], yy, ls='none', marker='o', color=ORANGE, mfc=SURFACE, mec=ORANGE, mew=1.1, ms=4.2, label='package B, independent payloads', zorder=3)
    ax.set_yticks(yy, [short(CLASSES33[i]) for i in keep], fontsize=6.5); ax.invert_yaxis()
    ax.grid(axis='y', visible=False); ax.tick_params(axis='y', length=0)
    ax.set(xlim=(0, 1.02), xlabel='CMAT + AWGN recall at SINR ≥ 0 dB', ylim=(len(keep) - 0.4, -0.6))
    ax.xaxis.set_major_formatter(PCT)
    ax.legend(loc='lower center', bbox_to_anchor=(0.35, 1.0), ncol=1, fontsize=6.5)
    save(fig, g, 'nz_inh_recall_package_a_vs_b',
         pd.DataFrame([dict(waveform=CLASSES33[i], recall_package_a=ra[i], recall_package_b=rb[i], drop=ra[i] - rb[i]) for i in keep]))
    # synthetic validation against the real captures
    res = json.load(open(os.path.join(NZ_RESULTS, 'results.json')))
    key = {B: 'nz_inh_noaug', BA: 'nz_inh_baseline', CM: 'nz_inh_cmat'}
    cats = ['clean', '+ AWGN', '+ channels\n+ AWGN', 'package\nA', 'package\nB']
    vals = {r: [res[key[r]]['val_clean']['acc'], res[key[r]]['val_awgn']['acc'], res[key[r]]['val_cmat_inh']['acc'],
                acc(A['y'], A['pred'][r]), acc(Bp['y'], Bp['pred'][r])] for r in ROLES}
    fig, ax = plt.subplots(figsize=(W1, 2.45))
    dots(ax, cats, vals, ROLES)
    synthetic_real_axis(ax)
    save(fig, g, 'nz_inh_synthetic_vs_real',
         pd.DataFrame([dict(test=('synthetic validation, ' if i < 3 else 'real captures, ') + c.replace('\n', ' '), model=r, accuracy=v)
                       for r in ROLES for i, (c, v) in enumerate(zip(cats, vals[r]))]))


def fig_nz_powder(S):
    g = f'{NZG}/powder'
    get = lambda env: {NZ_TAG[d['tag']]: d for d in S if d['env'] == env}
    for env, name, ncol in (('p1016', 'nz_powder1016_accuracy_vs_sinr', 2), ('p1023', 'nz_powder1023_accuracy_vs_sinr', 3),
                            ('p1107', 'nz_powder1107_accuracy_vs_sinr', 3)):
        rows = []
        fig, axes = plt.subplots(1, ncol, figsize=(W2, 2.45 if ncol == 2 else 2.3), sharey=True)
        for ax, (t, d) in zip(axes, get(env).items()):
            acc_panel(ax, d, ROLES, rows, t); ax.set_title(t); snr_axis(ax, 'window SINR, dB', sparse=ncol == 3)
        axes[0].set_ylabel('waveform accuracy')
        if ncol == 2:
            axes[0].legend(loc='lower right')
        else:
            top_legend(fig, ROLES)
        fig.subplots_adjust(wspace=0.08)
        save(fig, g, name, pd.DataFrame(rows))
    # 2026-11-07 by TX gain: waveform accuracy over the signal observations
    T = get('p1107'); rows = []
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.5), sharey=True, gridspec_kw=dict(width_ratios=[8, 5, 4]))
    for ax, (t, d) in zip(axes, T.items()):
        sig = ~d['noise']; gains = np.unique(d['gain'][sig])
        med = [np.median(d['snr'][sig & (d['gain'] == q)]) for q in gains]
        for r in ROLES:
            a = [acc(d['y'], d['pred'][r], sig & (d['gain'] == q)) for q in gains]
            line(ax, gains, a, r)
            rows += [dict(link=t, model=r, tx_gain_db=q, median_sinr_db=m, waveform_accuracy=v,
                          signal_called_noise=float(np.mean(d['pred'][r][sig & (d['gain'] == q)] == NZ)),
                          observations=int((sig & (d['gain'] == q)).sum())) for q, m, v in zip(gains, med, a)]
        ax.set_xticks(gains, [f'{q}\n{m:.0f}'.replace('-', '−') for q, m in zip(gains, med)], fontsize=6.5)
        ax.set(title=t, ylim=(0, 1.02), xlim=(gains[0] - 2.5, gains[-1] + 2.5)); ax.yaxis.set_major_formatter(PCT)
    axes[0].set_ylabel('waveform accuracy'); top_legend(fig, ROLES)
    axes[1].set_xlabel('TX gain setting, dB, over the median window SINR at that gain, dB')
    fig.subplots_adjust(wspace=0.08)
    save(fig, g, 'nz_powder1107_accuracy_vs_tx_gain', pd.DataFrame(rows))
    # all days combined
    day = {'p1016': '10-16', 'p1023': '10-23', 'p1107': '11-07'}
    recs = [dict(d, day=day[d['env']], label=NZ_TAG[d['tag']]) for d in S if d['env'] != 'inh']
    all_days_set(recs, CLASSES33, f'{g}/all_days', 'nz_', windows=False)


def copy_examples():
    """Example-window spectra from the campaign notebooks (PNG only; they need the raw windows and the source library)."""
    out = os.path.join(FIG_DIR, 'powder'); os.makedirs(out, exist_ok=True)
    for exp, pre, camp in (('powder1023_cmat', '9', 'powder1023'), ('powder_ota_cmat', '11', 'powder1016')):
        for letter, band in zip('abc', ('low', 'medium', 'high')):
            src = os.path.join(_res(exp), 'figures', f'{pre}{letter}_examples_{band}.png')
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(out, f'{camp}_example_windows_{band}_sinr.png'))
                MANIFEST.append(dict(group='powder', name=f'{camp}_example_windows_{band}_sinr', width_in='', height_in='', data=''))
                print(f'  copied powder/{camp}_example_windows_{band}_sinr.png', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='', help='run only the steps whose name contains this text')
    a = ap.parse_args()
    DATA = load_sets()
    DATA.sort(key=lambda d: ENV_ORDER.index(d['env']))   # stable: HCRO, InH, POWDER by date
    steps = [('cross accuracy_by_test_set', lambda: fig_accuracy_by_test_set(DATA)),
             ('cross snr_by_test_set', lambda: fig_snr_by_test_set(DATA)),
             ('cross channel_libraries', fig_channel_libraries),
             ('cross per_waveform', lambda: fig_per_waveform(DATA)),
             ('cross recall_heatmap', lambda: fig_recall_heatmap(DATA)),
             ('hcro', lambda: fig_hcro(DATA)),
             ('inh', lambda: fig_inh(DATA)),
             ('powder', lambda: fig_powder(DATA)),
             ('all_days powder', lambda: fig_powder_all_days(DATA)),
             ('noise_class cross', lambda: fig_nz_cross(NZS())),
             ('noise_class hcro', fig_nz_hcro),
             ('noise_class inh', lambda: fig_nz_inh(NZS())),
             ('noise_class powder', lambda: fig_nz_powder(NZS())),
             ('examples', copy_examples)]
    _nz = []

    def NZS():   # the noise-class test sets, loaded once and only when a step needs them
        if not _nz:
            _nz.extend(load_nz_all())
        return _nz
    for name, fn in steps:
        if a.only in name:
            print(name, flush=True); fn()
    if not a.only:
        pd.DataFrame(MANIFEST).to_csv(os.path.join(FIG_DIR, 'manifest.csv'), index=False)
