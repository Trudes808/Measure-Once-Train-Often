"""Result tables of the report_figures packet: tables/<name>.csv (raw numbers), .md and .tex (formatted).

    python make_tables.py                        # everything
    python make_tables.py --only all_days        # POWDER all-days tables only
    python make_tables.py --only noise_class     # noise-class tables only (prefix nz_)

Every number is computed from the experiments' saved predictions and results.json files. Accuracy counts transformer
observations (two per 1024-sample window). Accuracies in the CSV files are fractions; the .md and .tex files print %.
"""
import json, os
import numpy as np
import pandas as pd
from packet_common import *   # noqa: F401,F403
from packet_common import _npz, _res
from make_figures import (ENV_ORDER, row_label, pooled, hcro_meta, INH_SCENARIO_1LINE, NODE, powder_day_sets, pool,
                          signal_or_noise, nz_label, hcro_noise_record, DAY_NOTE, FAMILY, NOISE_BLOCK, silent_classes)

PCTF = lambda v: '-' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{100 * v:.1f}%'
TEX = {'\u2192': r'$\rightarrow$', '\u2194': r'$\leftrightarrow$', '\u2265': r'$\geq$', '\u00b7': r'$\cdot$', '\u2212': '$-$',
       '%': r'\%', '_': r'\_', '&': r'\&', '#': r'\#', '|H|': r'$|H|$'}


def tex_escape(s):
    s = str(s)
    for k, v in TEX.items():
        s = s.replace(k, v)
    return s


def emit(name, df, caption, pct=(), fmt=None, index_cols=1):
    """df holds raw values. pct: columns printed as percentages. fmt: {column: format function}."""
    os.makedirs(TABLE_DIR, exist_ok=True)
    df.to_csv(os.path.join(TABLE_DIR, name + '.csv'), index=False)
    fmt = dict(fmt or {})
    for c in pct:
        fmt[c] = PCTF
    out = df.copy()
    for c in out.columns:
        f = fmt.get(c, lambda v: '-' if (isinstance(v, float) and np.isnan(v)) else (f'{v:,}' if isinstance(v, (int, np.integer)) else str(v)))
        out[c] = [f(v) for v in df[c]]
    num = [c in fmt or pd.api.types.is_numeric_dtype(df[c]) for c in df.columns]
    with open(os.path.join(TABLE_DIR, name + '.md'), 'w', encoding='utf-8') as f:
        f.write(f'**{caption}**\n\n')
        f.write('| ' + ' | '.join(c.replace('|', '\\|') for c in out.columns) + ' |\n')
        f.write('|' + '|'.join('---:' if n else '---' for n in num) + '|\n')
        for row in out.itertuples(index=False):
            f.write('| ' + ' | '.join(str(v).replace('|', '\\|') for v in row) + ' |\n')
    with open(os.path.join(TABLE_DIR, name + '.tex'), 'w', encoding='utf-8') as f:
        f.write(f'% {caption}\n% needs \\usepackage{{booktabs}}; wrap in table / table* and add \\caption, \\label\n')
        f.write('\\begin{tabular}{' + ''.join('r' if n else 'l' for n in num) + '}\n\\toprule\n')
        f.write(' & '.join(tex_escape(c) for c in out.columns) + ' \\\\\n\\midrule\n')
        for row in out.itertuples(index=False):
            f.write(' & '.join(tex_escape(v) for v in row) + ' \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
    print(f'  table {name}: {len(df)} rows', flush=True)
    return out


F1 = lambda v: '-' if (isinstance(v, float) and np.isnan(v)) else f'{v:.1f}'.replace('-0.0', '0.0')   # no negative zero
F0 = lambda v: '-' if (isinstance(v, float) and np.isnan(v)) else f'{v:.0f}'
INT = lambda v: f'{int(v):,}'


# ----------------------------------------------------------------------------------------------------------------------
def t_test_sets(DATA):
    rows = []
    for d in DATA:
        s = d['snr']
        rows.append({'test set': row_label(d), 'payloads': d['package'], 'receiver': d['rx'], 'classes': len(np.unique(d['y'])),
                     'observations': len(d['y']), 'median SNR, dB': float(np.nanmedian(s)),
                     'SNR p10, dB': float(np.nanpercentile(s, 10)), 'SNR p90, dB': float(np.nanpercentile(s, 90)),
                     'share at SNR \u2265 0 dB': float(np.nanmean(s >= 0)), 'SNR measure': d['snr_measure'],
                     'CMAT library': d['channels']})
    emit('test_sets', pd.DataFrame(rows), 'Test sets: what each one is',
         pct=['share at SNR \u2265 0 dB'], fmt={'median SNR, dB': F1, 'SNR p10, dB': F1, 'SNR p90, dB': F1, 'observations': INT})


def t_accuracy_summary(DATA):
    rows = []
    for d in DATA:
        m = d['snr'] >= 0
        rows.append({'test set': row_label(d), 'observations, SNR \u2265 0 dB': int(m.sum()),
                     **{f'{r}, SNR \u2265 0 dB': acc(d['y'], d['pred'][r], m) for r in ROLES},
                     'observations, all': len(d['y']), **{f'{r}, all': acc(d['y'], d['pred'][r]) for r in ROLES}})
    df = pd.DataFrame(rows)
    emit('accuracy_summary', df, 'Accuracy of the three models on every test set, at SNR \u2265 0 dB and on all observations',
         pct=[c for c in df.columns if c.split(',')[0] in ROLES],
         fmt={'observations, SNR \u2265 0 dB': INT, 'observations, all': INT})
    # compact version for the paper: SNR >= 0 dB only, with the CMAT gain
    c = pd.DataFrame({'test set': df['test set'], **{r: df[f'{r}, SNR \u2265 0 dB'] for r in ROLES}})
    c['CMAT gain over Baseline + AWGN, points'] = 100 * (c[CM] - c[BA])
    emit('accuracy_summary_snr_ge_0', c, 'Accuracy at SNR \u2265 0 dB', pct=ROLES, fmt={'CMAT gain over Baseline + AWGN, points': F1})


def t_accuracy_by_snr(DATA):
    rows = []
    for d in DATA:
        for r in ROLES:
            a, n = acc_bins(d['y'], d['pred'][r], d['snr'])
            rows.append({'test set': row_label(d), 'model': r, **{f'{lo:g} to {hi:g} dB': v for lo, hi, v in zip(EDGES[:-1], EDGES[1:], a)}})
        n = [int(((d['snr'] >= lo) & (d['snr'] < hi)).sum()) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
        rows.append({'test set': row_label(d), 'model': 'observations', **{f'{lo:g} to {hi:g} dB': float(k) for lo, hi, k in zip(EDGES[:-1], EDGES[1:], n)}})
    df = pd.DataFrame(rows)
    bins = [c for c in df.columns if c.endswith('dB')]
    df.to_csv(os.path.join(TABLE_DIR, 'accuracy_by_snr.csv'), index=False)
    acc_rows = df[df.model != 'observations']
    emit('accuracy_by_snr', acc_rows, 'Accuracy by SNR bin; bins with fewer than 200 observations are left out', pct=bins)
    df.to_csv(os.path.join(TABLE_DIR, 'accuracy_by_snr.csv'), index=False)   # keep the observation counts in the CSV


def t_channel_libraries():
    rows = []
    def add(lib, group, g, captures):
        rows.append({'library': lib, 'link or run': group, 'estimates': len(g), 'captures': captures,
                     'estimate SNR, dB': float(g.snr_db.median()) if 'snr_db' in g else np.nan,
                     'RMS delay spread, ns': float(g.rms_delay_ns.median()),
                     'delay spread p10, ns': float(g.rms_delay_ns.quantile(0.1)), 'delay spread p90, ns': float(g.rms_delay_ns.quantile(0.9)),
                     'std of |H|, dB': float(g.std_absH_db.median())})
    h = library_index('HCRO'); add('HCRO', 'mobile OFDM capture 6.3.s5.0937', h, 1)
    i = library_index('InH'); i['run'] = i['run'].astype(str)
    add('InH', 'all 13 runs', i, 26)
    for r in INH_SCENARIO_1LINE:
        add('InH', f'run {r}: {INH_SCENARIO_1LINE[r]}', i[i.run == r], 2)
    p = library_index('POWDER'); add('POWDER 2026-10-09', 'all five links', p, p.groupby(['session', 'link', 'rep']).ngroups)
    for link, g in p.groupby('link'):
        add('POWDER 2026-10-09', NODE(link), g, g.groupby(['session', 'rep']).ngroups)
    for lib, lab in (('POWDER_1023', 'POWDER 2026-10-23'), ('POWDER_1107', 'POWDER 2026-11-07')):
        x = library_index(lib); add(lab, 'all three links', x, x.groupby(['link', 'capture']).ngroups)
        for link, tag in (('moran->ustar_roof', 'x310'), ('ebc->guesthouse', 'ebc_gh'), ('guesthouse->ebc', 'gh_ebc')):
            g = x[x.link == link]; add(lab, LINK_LABEL[tag], g, g.capture.nunique())
    df = pd.DataFrame(rows)
    emit('channel_libraries', df, 'Measured channel libraries: medians per library and per link or run',
         fmt={c: F1 if 'SNR' in c or 'std' in c else F0 for c in df.columns[4:]} | {'estimates': INT})


def t_models():
    R = {e: json.load(open(os.path.join(_res(e), 'results.json'))) for e in
         ('inh_cmat', 'powder_cmat', 'powder_ota_cmat', 'powder1023_cmat', 'powder1107_cmat')}
    H = {**json.load(open(os.path.join(TPR, 'hcro_noaug', 'results.json'))), **json.load(open(os.path.join(TPR, 'hcro_noise', 'results.json')))}
    be = lambda d, k: d[k].get('best_epoch')
    S6, S32 = 'six-class, 10,000 windows per class at 30.72 MS/s', '32-class, 4,000 windows per class at native rates'
    rows = [
        # name in packet, used for, run, synthetic set, channels, mapping, AWGN, best epoch
        (B, 'HCRO; POWDER 10-09', 'noaug', S6, 'none', '-', 'none', be(H, 'noaug')),
        (BA, 'HCRO', 'ssmfix_baseline', S6, 'none', '-', '5 to 30 dB', be(H, 'ssmfix_baseline')),
        (CM, 'HCRO', 'ssmfix_shiftfix_cmat', S6, 'HCRO, 308 estimates', 'original FFT mapping, shift fixed', '5 to 30 dB', be(H, 'ssmfix_shiftfix_cmat')),
        (B, 'HCRO noise-class variant', 'nz_noaug', S6 + ', OFDM replaced by noise', 'none', '-', 'none', be(H, 'nz_noaug')),
        (BA, 'HCRO noise-class variant', 'nz_baseline', S6 + ', OFDM replaced by noise', 'none', '-', '5 to 30 dB', be(H, 'nz_baseline')),
        (CM, 'HCRO noise-class variant', 'nz_cmat_long', S6 + ', OFDM replaced by noise', 'HCRO, 308 estimates; not applied to noise', 'original FFT mapping, shift fixed', '5 to 30 dB', be(H, 'nz_cmat_long')),
        (BA, 'POWDER 10-09', 'powder_baseline', S6, 'none', '-', '5 to 30 dB', be(R['powder_cmat'], 'powder_baseline')),
        (CM, 'POWDER 10-09', 'powder_cmatphys', S6, 'POWDER 10-09 training split, 36 estimates', 'physical', '5 to 30 dB', be(R['powder_cmat'], 'powder_cmatphys')),
        (CM + ', original FFT mapping', 'POWDER 10-09', 'powder_cmat', S6, 'POWDER 10-09 training split, 36 estimates', 'original FFT mapping, shift fixed', '5 to 30 dB', be(R['powder_cmat'], 'powder_cmat')),
        (B, 'InH; POWDER 10-16, 10-23, 11-07', 'inh_noaug', S32, 'none', '-', 'none', be(R['inh_cmat'], 'inh_noaug')),
        (BA, 'InH; POWDER 10-16, 10-23, 11-07', 'inh_baseline', S32, 'none', '-', '0 to 30 dB', be(R['inh_cmat'], 'inh_baseline')),
        (RP, 'InH; POWDER 10-16, 10-23, 11-07', 'inh_phase', S32, '360 flat channels with a random phase', 'physical', '0 to 30 dB', be(R['inh_cmat'], 'inh_phase')),
        (CM, 'InH', 'inh_cmat', S32, 'InH, 3,453 estimates, all 13 runs', 'physical', '0 to 30 dB', be(R['inh_cmat'], 'inh_cmat')),
        (CM + ', held-out runs', 'InH', 'inh_cmat_foldX', S32, 'InH fold X, 1,868 estimates, 7 runs', 'physical', '0 to 30 dB', be(R['inh_cmat'], 'inh_cmat_foldX')),
        (CM + ', held-out runs', 'InH', 'inh_cmat_foldY', S32, 'InH fold Y, 1,585 estimates, 6 runs', 'physical', '0 to 30 dB', be(R['inh_cmat'], 'inh_cmat_foldY')),
        (CM + ', original FFT mapping', 'InH', 'inh_cmat_fft', S32, 'InH, 3,453 estimates', 'original FFT mapping, shift fixed', '0 to 30 dB', be(R['inh_cmat'], 'inh_cmat_fft')),
        (CM, 'POWDER 10-16', 'ota_cmat', S32, 'POWDER 10-09, 126 estimates, five links', 'physical', '0 to 30 dB', be(R['powder_ota_cmat'], 'ota_cmat')),
        (CM + ', Moran-link channels', 'POWDER 10-16', 'ota_cmat_moran', S32, 'POWDER 10-09, 108 estimates, Moran-transmitted links', 'physical', '0 to 30 dB', be(R['powder_ota_cmat'], 'ota_cmat_moran')),
        (CM + ', USTAR-link channels', 'POWDER 10-16', 'ota_cmat_ustar', S32, 'POWDER 10-09, 18 estimates, USTAR-transmitted links', 'physical', '0 to 30 dB', be(R['powder_ota_cmat'], 'ota_cmat_ustar')),
        (BA + ', AWGN −10 to 30 dB', 'POWDER 10-16', 'ota_lowsnr_baseline', S32, 'none', '-', '−10 to 30 dB', be(R['powder_ota_cmat'], 'ota_lowsnr_baseline')),
        (CM + ', AWGN −10 to 30 dB', 'POWDER 10-16', 'ota_lowsnr_cmat', S32, 'POWDER 10-09, 126 estimates', 'physical', '−10 to 30 dB', be(R['powder_ota_cmat'], 'ota_lowsnr_cmat')),
        (CM, 'POWDER 10-23', 'p1023_cmat', S32, 'POWDER 10-23, 135 estimates, three links', 'physical', '0 to 30 dB', be(R['powder1023_cmat'], 'p1023_cmat')),
        (CM + ', X310-link channels', 'POWDER 10-23', 'p1023_cmat_x310', S32, 'POWDER 10-23, 45 estimates, Moran \u2192 USTAR roof', 'physical', '0 to 30 dB', be(R['powder1023_cmat'], 'p1023_cmat_x310')),
        (CM + ', B210-link channels', 'POWDER 10-23', 'p1023_cmat_b210', S32, 'POWDER 10-23, 90 estimates, EBC \u2194 Guesthouse', 'physical', '0 to 30 dB', be(R['powder1023_cmat'], 'p1023_cmat_b210')),
        (CM + ', 10-09 + 10-23 channels', 'POWDER 10-23', 'p1023_cmat_both', S32, 'POWDER 10-09 and 10-23, 261 estimates', 'physical', '0 to 30 dB', be(R['powder1023_cmat'], 'p1023_cmat_both')),
        (CM + ', 10-23 channels with random phase', 'POWDER 10-23', 'p1023_cmat_rphase', S32, 'POWDER 10-23, each estimate with 8 random phases, 1,080', 'physical', '0 to 30 dB', be(R['powder1023_cmat'], 'p1023_cmat_rphase')),
        (CM, 'POWDER 11-07', 'p1107_cmat', S32, 'POWDER 11-07, 135 estimates, three links', 'physical', '0 to 30 dB', be(R['powder1107_cmat'], 'p1107_cmat')),
        (CM + ', AWGN 5 to 30 dB', 'POWDER 11-07', 'p1107_cmat_snr5', S32, 'POWDER 11-07, 135 estimates', 'physical', '5 to 30 dB', be(R['powder1107_cmat'], 'p1107_cmat_snr5')),
    ]
    df = pd.DataFrame(rows, columns=['name in this packet', 'used for', 'run', 'synthetic training set', 'training channels',
                                     'channel mapping', 'training AWGN', 'best epoch'])
    emit('models', df, 'Every model in the packet: training data and the run it comes from', fmt={'best epoch': lambda v: '-' if v is None else str(int(v))})


def t_hcro():
    main, noise = load_hcro('main'), load_hcro('noise')
    res = json.load(open(os.path.join(TPR, 'hcro_noaug', 'results.json')))
    rz = json.load(open(os.path.join(TPR, 'hcro_noise', 'results.json')))
    key = {B: 'noaug', BA: 'ssmfix_baseline', CM: 'ssmfix_shiftfix_cmat'}
    keyz = {B: 'nz_noaug', BA: 'nz_baseline', CM: 'nz_cmat_long'}
    rows = []
    for variant, d, rr, kk in (('six classes', main, res, key), ('noise class in place of OFDM', noise, rz, keyz)):
        isn = d['y'] == d['classes'].index('noise') if 'noise' in d['classes'] else np.zeros(len(d['y']), bool)
        for r in ROLES:
            y, p, s = d['y'], d['pred'][r], d['snr']
            rows.append({'test set': variant, 'model': r, 'synthetic val, clean': rr[kk[r]]['val_clean']['acc'],
                         'synthetic val, AWGN': rr[kk[r]]['val_awgn']['acc'], 'synthetic val, channels + AWGN': rr[kk[r]]['val_cmat']['acc'],
                         'real, SNR \u2265 0 dB': acc(y, p, s >= 0), 'real, SNR \u2265 5 dB': acc(y, p, s >= 5),
                         'real, all windows': acc(y, p), 'real, noise windows': acc(y, p, isn) if isn.any() else np.nan})
    df = pd.DataFrame(rows)
    emit('hcro_results', df, 'HCRO: synthetic validation and real-capture accuracy', pct=list(df.columns[2:]))
    m = main['snr'] >= 0
    rows = [{'waveform': short(c), 'observations': int((m & (main['y'] == i)).sum()),
             **{r: recall_per_class(main['y'], main['pred'][r], 6, m)[i] for r in ROLES}} for i, c in enumerate(main['classes'])]
    emit('hcro_recall_per_class', pd.DataFrame(rows), 'HCRO: recall per waveform at SNR \u2265 0 dB', pct=ROLES, fmt={'observations': INT})
    # by capture condition
    meta, condition = hcro_meta()
    cond = np.array([condition(f) for f in main['fname']])
    rows = [{'condition': c, 'captures': len(np.unique(main['fname'][(cond == c)])), 'observations, SNR \u2265 0 dB': int((m & (cond == c)).sum()),
             'median SNR, dB': float(np.median(main['snr'][cond == c])),
             **{r: acc(main['y'], main['pred'][r], m & (cond == c)) for r in ROLES}} for c in ('S2 fixed', 'S5 fixed', 'gate', 'mobile')]
    emit('hcro_by_condition', pd.DataFrame(rows), 'HCRO: accuracy at SNR \u2265 0 dB by capture condition', pct=ROLES,
         fmt={'observations, SNR \u2265 0 dB': INT, 'median SNR, dB': F1})
    return main


def t_inh():
    A, Bp = load_inh('A'), load_inh('B')
    res = json.load(open(os.path.join(_res('inh_cmat'), 'results.json')))
    key = {B: 'inh_noaug', BA: 'inh_baseline', RP: 'inh_phase', CM: 'inh_cmat', CM + ', held-out runs': 'inh_cmat_oof',
           CM + ', original FFT mapping': 'inh_cmat_fft'}
    rows = []
    for r, k in key.items():
        v = res[k]
        rows.append({'model': r, 'synthetic val, clean': v['val_clean']['acc'] if 'val_clean' in v else np.nan,
                     'synthetic val, AWGN': v['val_awgn']['acc'] if 'val_awgn' in v else np.nan,
                     'synthetic val, channels + AWGN': v['val_cmat']['acc'] if 'val_cmat' in v else np.nan,
                     'package A, all': acc(A['y'], A['pred'][r]), 'package A, SINR \u2265 0 dB': acc(A['y'], A['pred'][r], A['snr'] >= 0),
                     'package A, SINR \u2265 10 dB': acc(A['y'], A['pred'][r], A['snr'] >= 10),
                     'package B, all': acc(Bp['y'], Bp['pred'][r]), 'package B, SINR \u2265 0 dB': acc(Bp['y'], Bp['pred'][r], Bp['snr'] >= 0),
                     'package B, SINR \u2265 10 dB': acc(Bp['y'], Bp['pred'][r], Bp['snr'] >= 10)})
    df = pd.DataFrame(rows)
    emit('inh_results', df, 'InH: synthetic validation and real accuracy on packages A and B', pct=list(df.columns[1:]))
    idx = library_index('InH'); idx['run'] = idx['run'].astype(str)
    names = [BA, RP, CM, CM + ', held-out runs']
    rows = []
    for r in INH_SCENARIO_1LINE:
        g = idx[idx.run == r]
        row = {'run': r, 'scenario': INH_SCENARIO_1LINE[r], 'header SNR, dB': float(g.header_wb_snr_db.median()),
               'RMS delay spread, ns': float(g.rms_delay_ns.median()), 'std of |H|, dB': float(g.std_absH_db.median())}
        for pkg, d in (('A', A), ('B', Bp)):
            for n in names:
                row[f'{pkg}: {n}'] = acc(d['y'], d['pred'][n], d['run'] == r)
        rows.append(row)
    df = pd.DataFrame(rows)
    emit('inh_per_run', df, 'InH: channel statistics and accuracy per run, all windows', pct=[c for c in df.columns if ': ' in c],
         fmt={'header SNR, dB': F1, 'RMS delay spread, ns': F0, 'std of |H|, dB': F1})
    ra = {n: recall_per_class(A['y'], A['pred'][n], 32, A['snr'] >= 0, min_n=50) for n in (BA, RP, CM)}
    rb = {n: recall_per_class(Bp['y'], Bp['pred'][n], 32, Bp['snr'] >= 0, min_n=50) for n in (BA, RP, CM)}
    rows = [{'waveform': short(c), **{f'A: {n}': ra[n][i] for n in ra}, **{f'B: {n}': rb[n][i] for n in rb},
             'CMAT drop from A to B, points': 100 * (ra[CM][i] - rb[CM][i])} for i, c in enumerate(CLASSES32)]
    df = pd.DataFrame(rows)
    emit('inh_recall_per_class', df, 'InH: recall per waveform at SINR \u2265 0 dB on packages A and B',
         pct=[c for c in df.columns if ': ' in c], fmt={'CMAT drop from A to B, points': F1})


def t_powder():
    # 2026-10-09
    d = _res('powder_cmat'); meta = _npz(d, 'test_meta.npz'); res = json.load(open(os.path.join(d, 'results.json')))
    classes = [str(c) for c in meta['classes']]; ofdm = classes.index('OFDM')
    runs = [(BA, 'powder_baseline', 'preds_powder_baseline.npz'), (CM, 'powder_cmatphys', 'preds_powder_cmatphys.npz'),
            (CM + ', original FFT mapping', 'powder_cmat', 'preds_powder_cmat.npz'),
            (BA + ', AWGN −10 to 30 dB', 'powder_lowsnr_baseline', 'preds_powder_lowsnr_baseline.npz'),
            (CM + ', AWGN −10 to 30 dB', 'powder_lowsnr_cmatphys', 'preds_powder_lowsnr_cmatphys.npz'),
            (CM + ', original FFT mapping, AWGN −10 to 30 dB', 'powder_lowsnr_cmat', 'preds_powder_lowsnr_cmat.npz'),
            (BA + ', HCRO run', 'hcro:ssmfix_baseline', 'preds_hcro_ssmfix_baseline.npz'),
            (CM + ', HCRO channels', 'hcro:ssmfix_shiftfix_cmat', 'preds_hcro_ssmfix_shiftfix_cmat.npz')]
    em = meta['em_snr'] >= 0; rs = meta['real_snr']; ry = np.full(len(rs), ofdm)
    rows = []
    for name, k, f in runs:
        z = np.load(os.path.join(d, f))
        rows.append({'model': name, 'run': k, 'synthetic val, clean': res[k]['val_clean']['acc'],
                     'emulated, AWGN only, 0 to 25 dB': acc(meta['em_y'], z['em_awgn_p'], em),
                     'emulated, held-out channels, 0 to 25 dB': acc(meta['em_y'], z['em_chan_p'], em),
                     'real OFDM recall, SNR \u2265 0 dB': acc(ry, z['real_p'], rs >= 0), 'real OFDM recall, SNR \u2265 5 dB': acc(ry, z['real_p'], rs >= 5),
                     'real HCRO, SNR \u2265 5 dB': acc(meta['hcro_y'], z['hcro_p'], meta['hcro_snr'] >= 5)})
    z = np.load(os.path.join(d, '_extra_noaug', 'preds_hcro_noaug.npz'))
    rows.insert(0, {'model': B, 'run': 'hcro:noaug', 'synthetic val, clean': np.nan,
                    'emulated, AWGN only, 0 to 25 dB': acc(meta['em_y'], z['em_awgn_p'], em) if 'em_awgn_p' in z.files else np.nan,
                    'emulated, held-out channels, 0 to 25 dB': acc(meta['em_y'], z['em_chan_p'], em),
                    'real OFDM recall, SNR \u2265 0 dB': acc(ry, z['real_p'], rs >= 0), 'real OFDM recall, SNR \u2265 5 dB': acc(ry, z['real_p'], rs >= 5),
                    'real HCRO, SNR \u2265 5 dB': np.nan})
    df = pd.DataFrame(rows)
    emit('powder1009_results', df, 'POWDER 2026-10-09: emulated six-class set, real OFDM and the cross-site check on HCRO', pct=list(df.columns[2:]))
    # 2026-10-16
    M, U = load_p1016('moran'), load_p1016('ustar')
    ref = U['presence'] == 'reference_supported'
    rows = [{'model': n, 'Moran, all': acc(M['y'], M['pred'][n]), 'Moran, SINR \u2265 -5 dB': acc(M['y'], M['pred'][n], M['snr'] >= -5),
             'Moran, SINR \u2265 0 dB': acc(M['y'], M['pred'][n], M['snr'] >= 0), 'USTAR, all': acc(U['y'], U['pred'][n]),
             'USTAR, SINR \u2265 -5 dB': acc(U['y'], U['pred'][n], U['snr'] >= -5), 'USTAR, SINR \u2265 0 dB': acc(U['y'], U['pred'][n], U['snr'] >= 0),
             'USTAR, reference-supported arrays': acc(U['y'], U['pred'][n], ref)} for n in M['pred']]
    df = pd.DataFrame(rows)
    emit('powder1016_results', df, 'POWDER 2026-10-16: accuracy on the Moran-transmitted and USTAR-transmitted sets', pct=list(df.columns[1:]))
    # 2026-10-23
    L = {t: load_p1023(t) for t in LINK_LABEL}
    res = json.load(open(os.path.join(_res('powder1023_cmat'), 'results.json')))
    runkey = {B: 'inh_noaug', BA: 'inh_baseline', RP: 'inh_phase', CM + ', InH channels': 'inh_cmat', CM + ', 10-09 channels': 'ota_cmat',
              CM: 'p1023_cmat', CM + ', X310-link channels': 'p1023_cmat_x310', CM + ', B210-link channels': 'p1023_cmat_b210',
              CM + ', 10-09 + 10-23 channels': 'p1023_cmat_both', CM + ', 10-23 channels with random phase': 'p1023_cmat_rphase'}
    rows = []
    for n, k in runkey.items():
        row = {'model': n}
        for t, d in L.items():
            row[f'{LINK_LABEL[t]}, all'] = acc(d['y'], d['pred'][n]); row[f'{LINK_LABEL[t]}, SINR \u2265 10 dB'] = acc(d['y'], d['pred'][n], d['snr'] >= 10)
        row['synthetic val, clean'] = res[k]['val_clean']['acc']; row['synthetic val, 10-23 channels + AWGN'] = res[k]['val_cmat_1023']['acc']
        rows.append(row)
    df = pd.DataFrame(rows)
    emit('powder1023_results', df, 'POWDER 2026-10-23: accuracy per link', pct=list(df.columns[1:]))
    # 2026-11-07
    S = {t: load_p1107(t) for t in LINK_LABEL}
    rows = []
    for t, d in S.items():
        for g in np.unique(d['gain']):
            m = d['gain'] == g
            rows.append({'link': LINK_LABEL[t], 'TX gain, dB': int(g), 'median SINR, dB': float(np.median(d['snr'][m])),
                         'observations': int(m.sum()), **{n: acc(d['y'], d['pred'][n], m) for n in d['pred']}})
    df = pd.DataFrame(rows)
    emit('powder1107_by_tx_gain', df, 'POWDER 2026-11-07: accuracy per link and TX gain setting', pct=list(df.columns[4:]),
         fmt={'median SINR, dB': F1, 'observations': INT})
    rows = []
    for t, d in S.items():
        rows.append({'link': LINK_LABEL[t], 'share of windows below 5 dB': float(np.mean(d['snr'] < 5)),
                     **{f'{n}, {lab}': acc(d['y'], d['pred'][n], m) for n in (CM, CM + ', AWGN 5 to 30 dB')
                        for lab, m in (('all', None), ('SINR -5 to 0 dB', (d['snr'] >= -5) & (d['snr'] < 0)), ('SINR \u2265 5 dB', d['snr'] >= 5))}})
    df = pd.DataFrame(rows)
    emit('powder1107_training_awgn_range', df, 'POWDER 2026-11-07: training AWGN of 0 to 30 dB against 5 to 30 dB, same channels', pct=list(df.columns[1:]))


def t_waveforms():
    """The 32-class library as transmitted in the InH campaign (metadata/snippets.csv, run 1)."""
    s = pd.read_csv('/mnt/hdd/waveform_datasets/InH_cleaned/metadata/snippets.csv')
    s = s[s.run.astype(str) == '1']
    s['bw'] = (s.obw99_high_hz - s.obw99_low_hz) / 1e6
    fam = {c: n for n, lo, hi in (('protocol', 0, 12), ('digital modulation', 12, 21), ('analog', 21, 24), ('radar', 24, 32))
           for c in CLASSES32[lo:hi]}
    rate = lambda v: f'{v / 1e6:g}'
    rows = []
    for c in CLASSES32:
        a, b = s[(s.class_name == c) & (s.package == 'A')], s[(s.class_name == c) & (s.package == 'B')]
        rows.append({'waveform': c, 'family': fam[c], 'tastes, package A': a.taste_id.nunique(), 'tastes, package B': b.taste_id.nunique(),
                     'native sample rate, MS/s': f'{rate(a.sample_rate_hz.min())} to {rate(a.sample_rate_hz.max())}',
                     '99% occupied bandwidth, MHz': f'{a.bw.min():.3g} to {a.bw.max():.3g}',
                     'taste length, samples': f'{a.samples_per_copy.min():,} to {a.samples_per_copy.max():,}'})
    emit('waveform_classes', pd.DataFrame(rows), 'The 32 waveform classes: tastes per package, native sample rates and occupied bandwidths (package A)',
         fmt={'tastes, package A': INT, 'tastes, package B': INT})


def t_hcro_captures(main):
    meta, condition = hcro_meta()
    lab = {'5GNR': '5G NR', 'Nbiot': 'NB-IoT', 'ssm': 'SSM'}
    rows = []
    for i, c in enumerate(main['classes']):
        files = np.unique(main['fname'][main['y'] == i]); e = [meta[f] for f in files]
        m = main['y'] == i
        rows.append({'waveform': lab.get(c, c), 'segments in the test set': len(files), 'total length, s': float(sum(x['length_s'] for x in e)),
                     'occupied band, MHz': float(np.median([x['freq_hi'] - x['freq_lo'] for x in e])),
                     'in-band SNR from the capture notes, dB': f"{min(x['approx_snr_db'] for x in e):.0f} to {max(x['approx_snr_db'] for x in e):.0f}",
                     'conditions': ', '.join(f'{k} {v}' for k, v in pd.Series([condition(f) for f in files]).value_counts().items()),
                     'observations': int(m.sum()), 'median wideband SNR, dB': float(np.median(main['snr'][m])),
                     'share at wideband SNR ≥ 0 dB': float(np.mean(main['snr'][m] >= 0))})
    emit('hcro_captures', pd.DataFrame(rows), 'HCRO test set per waveform', pct=['share at wideband SNR ≥ 0 dB'],
         fmt={'total length, s': F0, 'occupied band, MHz': lambda v: f'{v:.2g}', 'median wideband SNR, dB': F1, 'observations': INT})


def t_recall_by_waveform(DATA):
    groups = [('InH A', [d for d in DATA if d['name'].startswith('Package A')]), ('InH B', [d for d in DATA if d['name'].startswith('Package B')]),
              ('POWDER 10-16', [d for d in DATA if d['campaign'] == '2026-10-16']), ('POWDER 10-23', [d for d in DATA if d['campaign'] == '2026-10-23']),
              ('POWDER 11-07', [d for d in DATA if d['campaign'] == '2026-11-07'])]
    out = {'waveform': [short(c) for c in CLASSES32]}
    for gname, sets in groups:
        y, pred = pooled(sets)
        for r in ROLES:
            out[f'{gname}: {r}'] = recall_per_class(y, pred[r], 32, min_n=50)
    df = pd.DataFrame(out)
    emit('recall_by_waveform', df, 'Recall per waveform at SINR \u2265 0 dB; a dash marks fewer than 50 observations', pct=list(df.columns[1:]))


# ----------------------------------------------------------------------------------------------------------------------
# POWDER, all days combined (32-class models and, with prefix nz_, the noise-class models)
# ----------------------------------------------------------------------------------------------------------------------
def all_days_tables(recs, classes, pre, six=None):
    days = list(dict.fromkeys(d['day'] for d in recs))
    has_noise = any(d['noise'].any() for d in recs)
    nzi = len(classes) - 1
    rows = []

    def add(label, d):
        ge0, sig = d['snr'] >= 0, ~d['noise'] if 'noise' in d else np.ones(len(d['y']), bool)
        row = {'test sets': label, 'observations, SNR \u2265 0 dB': int(ge0.sum()),
               **{f'{r}, SNR \u2265 0 dB': acc(d['y'], d['pred'][r], ge0) for r in ROLES},
               'observations, all': int(sig.sum()), **{f'{r}, all': acc(d['y'], d['pred'][r], sig) for r in ROLES}}
        if has_noise:
            n = d['noise'] if 'noise' in d else np.zeros(len(d['y']), bool)
            row['noise observations'] = int(n.sum())
            row.update({f'{r}, noise called noise': float(np.mean(d['pred'][r][n] == nzi)) if n.any() else np.nan for r in ROLES})
        rows.append(row)
    for s6 in six or []:
        add(s6['label'], s6)
    for dy in days:
        ds = [d for d in recs if d['day'] == dy]
        for d in ds:
            add(f"{dy} \u00b7 {d['label']}", d)
        add(f'{dy} \u00b7 {DAY_NOTE[dy]} pooled', pool(ds))
    add(f'All days pooled, {days[0]} to {days[-1]}', pool(recs))
    df = pd.DataFrame(rows)
    emit(pre + 'powder_all_days_results', df,
         'POWDER, all days combined: ' + ('waveform accuracy and noise recall of the noise-class models' if has_noise else 'accuracy')
         + ' per test set, per day and over all days',
         pct=[c for c in df.columns if c.split(',')[0] in ROLES], fmt={c: INT for c in df.columns if 'observations' in c})
    # pooled accuracy by SINR bin, all days and per day
    rows = []
    for label, d in [('all days pooled', pool(recs))] + [(f'2026-{dy}', pool([x for x in recs if x['day'] == dy])) for dy in days]:
        for r in ROLES:
            a, n = acc_bins(d['y'], d['pred'][r], d['snr'])
            rows.append({'test sets': label, 'model': r, **{f'{lo:g} to {hi:g} dB': v for lo, hi, v in zip(EDGES[:-1], EDGES[1:], a)}})
        n = [int(((d['snr'] >= lo) & (d['snr'] < hi)).sum()) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
        rows.append({'test sets': label, 'model': 'observations', **{f'{lo:g} to {hi:g} dB': float(k) for lo, hi, k in zip(EDGES[:-1], EDGES[1:], n)}})
    df = pd.DataFrame(rows)
    bins = [c for c in df.columns if c.endswith('dB')]
    emit(pre + 'powder_all_days_accuracy_by_sinr', df[df.model != 'observations'],
         'POWDER, all days combined: ' + ('waveform accuracy of the noise-class models' if has_noise else 'accuracy')
         + ' by SINR bin; bins with fewer than 200 observations are left out', pct=bins)
    df.to_csv(os.path.join(TABLE_DIR, pre + 'powder_all_days_accuracy_by_sinr.csv'), index=False)   # CSV keeps the counts
    # recall per waveform, all days pooled
    P = pool(recs, signal_or_noise); k = len(classes)
    rec = {r: recall_per_class(P['y'], P['pred'][r], k, min_n=50) for r in ROLES}
    df = pd.DataFrame({'waveform': [short(c) for c in classes], 'observations': [int((P['y'] == i).sum()) for i in range(k)], **rec})
    df['CMAT gain over Baseline + AWGN, points'] = 100 * (df[CM] - df[BA])
    emit(pre + 'powder_all_days_recall_per_waveform', df,
         'POWDER, all days pooled: recall per ' + ('class of the noise-class models at SINR \u2265 0 dB (noise: every noise observation)'
                                                   if has_noise else 'waveform at SINR \u2265 0 dB'),
         pct=ROLES, fmt={'observations': INT, 'CMAT gain over Baseline + AWGN, points': F1})


def t_powder_all_days(DATA):
    six = [dict(label=row_label(d)[len('POWDER '):], y=d['y'], snr=d['snr'], pred=d['pred'])
           for d in DATA if d['env'] == 'POWDER' and d['campaign'] == '2026-10-09']
    all_days_tables(powder_day_sets(DATA), CLASSES32, '', six)


# ----------------------------------------------------------------------------------------------------------------------
# Noise-class models (experiments/noise_class)
# ----------------------------------------------------------------------------------------------------------------------
def t_noise_class():
    S = load_nz_all()
    res = json.load(open(os.path.join(NZ_RESULTS, 'results.json')))
    cat = lambda ds, f: np.concatenate([f(d) for d in ds])
    pooled_rows = [('InH, both packages', S[:2]), ('POWDER, all days', S[2:]), ('all ten test sets', S)]
    per_set = [(nz_label(d), [d]) for d in S]
    PCW = CLASSES33.index('Pulsed-CW')
    # the noise observations: those of the noise windows, and the transmitter-silent observations of signal windows
    ns = pd.read_csv(os.path.join(_res('noise_class'), 'noise_sets.csv')).set_index(['env', 'set'])
    rows = []
    for d in S:
        q = ns.loc[(d['env'], d['tag'])]; fs = d['fs'][d['cut']]
        rows.append({'test set': nz_label(d), 'signal observations': int((~d['noise']).sum()),
                     'noise observations: transmitter silent in a signal window': int(d['silent'].sum()),
                     'noise observations: noise windows': int(d['cut'].sum()),
                     'arrays': int(q.arrays), 'arrays with silent stretches': int(q.arrays_with_silence),
                     'captures with silence': int(q.captures_with_silence), 'captures giving training noise': int(q.train_captures),
                     'captures giving test noise': int(q.test_captures), 'candidate windows': int(q.candidates),
                     'dropped by the power gate': int(q.rejected_by_gate), 'real training windows': int(q.train_windows),
                     'noise-window sample rates, MS/s': f'{fs.min() / 1e6:g} to {fs.max() / 1e6:g}'})
    df = pd.DataFrame(rows)
    emit('nz_noise_windows', df, 'Noise class: the noise observations of each test set, and where its noise windows come from',
         fmt={c: INT for c in df.columns[1:-1]})
    # the six models
    lib = {'inh': 'InH, 3,453 estimates', 'p1016': 'POWDER 10-09, 126 estimates', 'p1023': 'POWDER 10-23, 135 estimates',
           'p1107': 'POWDER 11-07, 135 estimates'}
    libname = {x: v.split(',')[0] for x, v in lib.items()}   # the 10-16 test sets use the 10-09 library
    runs = [(B, 'InH; POWDER 10-16, 10-23, 11-07', 'nz_inh_noaug', 'none', 'none', None),
            (BA, 'InH; POWDER 10-16, 10-23, 11-07', 'nz_inh_baseline', 'none', '0 to 30 dB', None)] + \
           [(CM, NZ_NAME[e], k, lib[e] + '; not applied to noise', '0 to 30 dB', e) for e, k in NZ_CMAT.items()]
    rows = []
    for name, used, k, ch, awgn, e in runs:
        v = res[k]
        rows.append({'name in this packet': name, 'used for': used, 'run': k, 'training channels': ch, 'training AWGN': awgn,
                     'best epoch': v.get('best_epoch'), 'synthetic val, clean': v['val_clean']['acc'], 'synthetic val, AWGN': v['val_awgn']['acc'],
                     **{f'synthetic val, {libname[x]} channels + AWGN': (v[f'val_cmat_{x}']['acc'] if f'val_cmat_{x}' in v else np.nan) for x in NZ_CMAT}})
    df = pd.DataFrame(rows)
    emit('nz_models', df, 'Noise-class models: 33 classes, 4,000 windows per waveform class and 3,996 noise windows; '
                          'the 4,944 transmitter-silent observations of the waveform windows are labelled noise',
         pct=[c for c in df.columns if c.startswith('synthetic')], fmt={'best epoch': lambda v: '-' if v is None else str(int(v))})
    # summary per test set, HCRO noise variant included
    H = hcro_noise_record()
    sets = [('HCRO \u00b7 noise-class variant', H, H['nz'])] + [(nz_label(d), d, NZ) for d in S]
    rows = []
    for label, d, nz in sets:
        ge0, noise = d['snr'] >= 0, d['noise']
        rows.append({'test set': label, 'signal observations, SNR \u2265 0 dB': int(ge0.sum()),
                     **{f'{r}, waveform accuracy': acc(d['y'], d['pred'][r], ge0) for r in ROLES},
                     'noise observations': int(noise.sum()),
                     **{f'{r}, noise called noise': float(np.mean(d['pred'][r][noise] == nz)) for r in ROLES},
                     **{f'{r}, signal called noise': float(np.mean(d['pred'][r][ge0] == nz)) for r in ROLES}})
    df = pd.DataFrame(rows)
    emit('nz_accuracy_summary', df,
         'Noise-class models: waveform accuracy at SNR \u2265 0 dB, share of noise observations called noise, and share of signal observations at SNR \u2265 0 dB called noise',
         pct=[c for c in df.columns if c.split(',')[0] in ROLES], fmt={c: INT for c in df.columns if 'observations' in c})
    c = pd.DataFrame({'test set': df['test set'], **{r: df[f'{r}, waveform accuracy'] for r in ROLES},
                      'noise called noise, CMAT + AWGN': df[f'{CM}, noise called noise'],
                      'signal called noise, CMAT + AWGN': df[f'{CM}, signal called noise']})
    emit('nz_accuracy_summary_compact', c, 'Noise-class models: waveform accuracy at SNR \u2265 0 dB, and noise detection under CMAT + AWGN',
         pct=list(c.columns[1:]))
    # noise recall by where the noise observation comes from
    rows = []
    for label, ds in per_set + pooled_rows:
        cut, sil = cat(ds, lambda d: d['cut']), cat(ds, lambda d: d['silent'])
        pr = {r: cat(ds, lambda d: d['pred'][r]) for r in ROLES}
        rows.append({'test set': label, 'noise-window observations': int(cut.sum()),
                     **{f'{r}, noise windows': float(np.mean(pr[r][cut] == NZ)) for r in ROLES},
                     'transmitter-silent observations': int(sil.sum()),
                     **{f'{r}, transmitter silent': float(np.mean(pr[r][sil] == NZ)) for r in ROLES},
                     **{f'{r}, all noise': float(np.mean(pr[r][cut | sil] == NZ)) for r in ROLES}})
    df = pd.DataFrame(rows)
    emit('nz_noise_recall_by_source', df,
         'Noise-class models: share of noise observations called noise, for the noise windows and for the transmitter-silent observations of signal windows',
         pct=[c for c in df.columns if c.split(',')[0] in ROLES], fmt={c: INT for c in df.columns if 'observations' in c})
    # 32 against 33 classes on the same signal observations (the transmitter is on in all of them)
    rows = []
    for label, ds in per_set + pooled_rows:
        y, ge0 = cat(ds, lambda d: d['y']), cat(ds, lambda d: d['snr'] >= 0)
        row = {'test set': label, 'signal observations, SINR \u2265 0 dB': int(ge0.sum())}
        for r in ROLES:
            u, v = acc(y, cat(ds, lambda d: d['pred32'][r]), ge0), acc(y, cat(ds, lambda d: d['pred'][r]), ge0)
            row.update({f'{r}, 32 classes': u, f'{r}, 33 classes': v, f'{r}, change, points': 100 * (v - u)})
        rows.append(row)
    df = pd.DataFrame(rows)
    emit('nz_vs_32_classes', df, 'Waveform accuracy at SINR \u2265 0 dB without and with the noise class, same signal observations',
         pct=[c for c in df.columns if c.endswith('classes')],
         fmt={c: F1 for c in df.columns if 'points' in c} | {'signal observations, SINR \u2265 0 dB': INT})
    # transmitter-silent observations of signal windows (a pulse gap fills the observation): how many, and what the models call them
    rows = []
    for label, ds in per_set + pooled_rows:
        win, sil = cat(ds, lambda d: ~d['cut']), cat(ds, lambda d: d['silent'])
        ge0 = cat(ds, lambda d: d['snr_window'] >= 0)
        row = {'test set': label, 'observations of signal windows': int(win.sum()), 'transmitter silent': int(sil.sum()),
               'share silent': sil.sum() / win.sum(), 'silent, window SINR \u2265 0 dB': int((sil & ge0).sum()),
               'share silent, window SINR \u2265 0 dB': (sil & ge0).sum() / ge0.sum()}
        for r in (BA, CM):
            row[f'{r}, 32 classes: silent called Pulsed-CW'] = float(np.mean(cat(ds, lambda d: d['pred32'][r])[sil] == PCW))
        for r in ROLES:
            row[f'{r}, 33 classes: silent called noise'] = float(np.mean(cat(ds, lambda d: d['pred'][r])[sil] == NZ))
        rows.append(row)
    df = pd.DataFrame(rows)
    emit('nz_transmitter_silent_observations', df,
         'Observations of signal windows in which the transmitter is silent throughout: how many there are and what the models call them',
         pct=[c for c in df.columns if c.startswith('share') or 'called' in c],
         fmt={c: INT for c in ('observations of signal windows', 'transmitter silent', 'silent, window SINR \u2265 0 dB')})
    # the low-duty classes: recall when every observation carries its window's label, and with the silent ones labelled noise
    yw, sil, ge0 = cat(S, lambda d: d['y_window']), cat(S, lambda d: d['silent']), cat(S, lambda d: d['snr_window'] >= 0)
    p32, p33 = cat(S, lambda d: d['pred32'][CM]), cat(S, lambda d: d['pred'][CM])
    rows = []
    for i in silent_classes(S)[0]:
        m = ge0 & (yw == i); s_, on = m & sil, m & ~sil
        rows.append({'waveform': short(CLASSES33[i]), 'observations, window SINR \u2265 0 dB': int(m.sum()), 'transmitter silent': s_.sum() / m.sum(),
                     'window labels: recall, 32 classes': np.mean(p32[m] == i), 'window labels: recall, 33 classes': np.mean(p33[m] == i),
                     'observation labels: recall, 32 classes': np.mean(p32[on] == i), 'observation labels: recall, 33 classes': np.mean(p33[on] == i),
                     'silent: called Pulsed-CW, 32 classes': np.mean(p32[s_] == PCW), 'silent: called noise, 33 classes': np.mean(p33[s_] == NZ)})
    df = pd.DataFrame(rows)
    emit('nz_low_duty_classes', df,
         'Waveforms with at least 1% transmitter-silent observations: CMAT + AWGN recall at SINR \u2265 0 dB when every observation carries its window\'s label and when the silent ones are labelled noise, all ten test sets',
         pct=list(df.columns[2:]), fmt={'observations, window SINR \u2265 0 dB': INT})
    # what labelling per observation changes: the first runs (every observation labelled by its window, in training and
    # in the scores first reported) against the retrained models
    rows = []
    for label, ds, roles in [(l, d, ROLES) for l, d in pooled_rows] + [(l, d, [CM]) for l, d in per_set]:
        y, yw = cat(ds, lambda d: d['y']), cat(ds, lambda d: d['y_window'])
        ge0, gw = cat(ds, lambda d: d['snr'] >= 0), cat(ds, lambda d: d['snr_window'] >= 0)
        cut, sil = cat(ds, lambda d: d['cut']), cat(ds, lambda d: d['silent'])
        for r in roles:
            p1, p2 = cat(ds, lambda d: d['pred_v1'][r]), cat(ds, lambda d: d['pred'][r])
            rows.append({'test sets': label, 'model': r,
                         'accuracy: first runs, window labels': acc(yw, p1, gw),
                         'accuracy: first runs, observation labels': acc(y, p1, ge0),
                         'accuracy: retrained, observation labels': acc(y, p2, ge0),
                         'retraining, points': 100 * (acc(y, p2, ge0) - acc(y, p1, ge0)),
                         'silent called noise: first runs': float(np.mean(p1[sil] == NZ)),
                         'silent called noise: retrained': float(np.mean(p2[sil] == NZ)),
                         'noise windows called noise: first runs': float(np.mean(p1[cut] == NZ)),
                         'noise windows called noise: retrained': float(np.mean(p2[cut] == NZ)),
                         'signal called noise: first runs': float(np.mean(p1[ge0] == NZ)),
                         'signal called noise: retrained': float(np.mean(p2[ge0] == NZ))})
    df = pd.DataFrame(rows)
    emit('nz_observation_labels_effect', df,
         'Noise-class models before and after labelling per observation: the first runs labelled every observation by its window; accuracy and signal called noise at SINR \u2265 0 dB',
         pct=[c for c in df.columns[2:] if 'points' not in c], fmt={'retraining, points': F1}, index_cols=2)
    # signal called noise by SINR bin
    edges = np.arange(-25, 25.1, 5.0); rows = []
    groups = [('HCRO', [H], H['nz'])] + [(n, [d for d in S if d['env'] == e], NZ) for e, n in NZ_NAME.items()]
    for gname, ds, nz in groups:
        sig = lambda d: ~d['noise']
        s = np.concatenate([d['snr'][sig(d)] for d in ds])
        for r in ROLES:
            p = np.concatenate([d['pred'][r][sig(d)] for d in ds])
            a, n = acc_bins(np.full(len(p), nz), p, s, edges)
            rows.append({'test sets': gname, 'model': r, **{f'{lo:g} to {hi:g} dB': v for lo, hi, v in zip(edges[:-1], edges[1:], a)}})
    df = pd.DataFrame(rows)
    emit('nz_signal_called_noise_by_snr', df, 'Noise-class models: share of signal observations called noise, by SNR bin (at least 200 observations)',
         pct=list(df.columns[2:]))
    # noise observations called noise, by native sample rate
    rows = []
    for e, gname in NZ_NAME.items():
        ds = [d for d in S if d['env'] == e]
        fs, sil = cat(ds, lambda d: d['fs'][d['noise']]), cat(ds, lambda d: d['silent'][d['noise']])
        pr = {r: cat(ds, lambda d: d['pred'][r][d['noise']]) for r in ROLES}
        for f in np.unique(fs):
            m = fs == f
            rows.append({'test sets': gname, 'sample rate, MS/s': f'{f / 1e6:g}', 'noise observations': int(m.sum()),
                         'of them transmitter silent': int((m & sil).sum()),
                         **{r: float(np.mean(pr[r][m] == NZ)) for r in ROLES},
                         f'{CM}, noise windows': float(np.mean(pr[CM][m & ~sil] == NZ)) if (m & ~sil).any() else np.nan,
                         f'{CM}, transmitter silent': float(np.mean(pr[CM][m & sil] == NZ)) if (m & sil).sum() >= 20 else np.nan})
    df = pd.DataFrame(rows)
    emit('nz_noise_recall_by_sample_rate', df,
         'Noise-class models: share of noise observations called noise, by the native sample rate of the window; a dash marks fewer than 20 observations',
         pct=list(df.columns[4:]), fmt={'noise observations': INT, 'of them transmitter silent': INT}, index_cols=2)
    # what the 32-class models name a noise observation
    rows = []
    for e, gname in NZ_NAME.items():
        ds = [d for d in S if d['env'] == e]
        for r in ROLES:
            p = np.concatenate([d['pred32'][r][d['noise']] for d in ds])
            share = np.bincount(p, minlength=32) / len(p); top = np.argsort(-share)[:3]
            rows.append({'test sets': gname, 'model': r, 'noise observations': len(p),
                         **{f'{("first", "second", "third")[i]} choice': f'{short(CLASSES32[j])} {100 * share[j]:.0f}%' for i, j in enumerate(top)},
                         'waveforms named for at least 1%': int((share >= 0.01).sum())})
    emit('nz_32_class_models_on_noise', pd.DataFrame(rows), 'What the 32-class models name a noise observation', fmt={'noise observations': INT})
    # recall per class
    groups = [('InH A', [S[0]]), ('InH B', [S[1]])] + [(n, [d for d in S if d['env'] == e]) for e, n in list(NZ_NAME.items())[1:]]
    out = {'waveform': [short(c) for c in CLASSES33]}
    for gname, ds in groups:
        P = pool(ds, signal_or_noise)
        for r in ROLES:
            out[f'{gname}: {r}'] = recall_per_class(P['y'], P['pred'][r], 33, min_n=50)
    df = pd.DataFrame(out)
    emit('nz_recall_by_waveform', df, 'Noise-class models: recall per class at SINR \u2265 0 dB (noise: every noise observation); a dash marks fewer than 50 observations',
         pct=list(df.columns[1:]))
    # InH
    A, Bp = S[0], S[1]
    key = {B: 'nz_inh_noaug', BA: 'nz_inh_baseline', CM: 'nz_inh_cmat'}
    rows = []
    for r, k in key.items():
        v = res[k]; row = {'model': r, 'synthetic val, clean': v['val_clean']['acc'], 'synthetic val, AWGN': v['val_awgn']['acc'],
                           'synthetic val, channels + AWGN': v['val_cmat_inh']['acc']}
        for pkg, d in (('A', A), ('B', Bp)):
            sig = ~d['noise']
            row.update({f'package {pkg}, all': acc(d['y'], d['pred'][r], sig), f'package {pkg}, SINR \u2265 0 dB': acc(d['y'], d['pred'][r], d['snr'] >= 0),
                        f'package {pkg}, SINR \u2265 10 dB': acc(d['y'], d['pred'][r], d['snr'] >= 10),
                        f'package {pkg}, noise called noise': acc(d['y'], d['pred'][r], d['noise'])})
        rows.append(row)
    df = pd.DataFrame(rows)
    emit('nz_inh_results', df, 'InH, noise-class models: synthetic validation, waveform accuracy and noise recall on packages A and B', pct=list(df.columns[1:]))
    # POWDER 11-07 by TX gain
    rows = []
    for d in S:
        if d['env'] != 'p1107':
            continue
        sig = ~d['noise']
        for g in np.unique(d['gain'][sig]):
            m = sig & (d['gain'] == g)
            rows.append({'link': NZ_TAG[d['tag']], 'TX gain, dB': int(g), 'median SINR, dB': float(np.median(d['snr'][m])), 'observations': int(m.sum()),
                         **{r: acc(d['y'], d['pred'][r], m) for r in ROLES},
                         **{f'{r}, called noise': float(np.mean(d['pred'][r][m] == NZ)) for r in ROLES}})
    df = pd.DataFrame(rows)
    emit('nz_powder1107_by_tx_gain', df, 'POWDER 2026-11-07, noise-class models: waveform accuracy and share of signal observations called noise per TX gain',
         pct=list(df.columns[4:]), fmt={'median SINR, dB': F1, 'observations': INT})
    # POWDER all days
    day = {'p1016': '10-16', 'p1023': '10-23', 'p1107': '11-07'}
    all_days_tables([dict(d, day=day[d['env']], label=NZ_TAG[d['tag']]) for d in S if d['env'] != 'inh'], CLASSES33, 'nz_')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='', choices=['', 'all_days', 'noise_class'], help='rebuild one group of tables only')
    a = ap.parse_args()
    DATA = load_sets(); DATA.sort(key=lambda d: ENV_ORDER.index(d['env']))
    if not a.only:
        t_test_sets(DATA); t_accuracy_summary(DATA); t_accuracy_by_snr(DATA); t_channel_libraries(); t_models()
        main = t_hcro(); t_hcro_captures(main); t_inh(); t_powder(); t_recall_by_waveform(DATA); t_waveforms()
    if a.only in ('', 'all_days'):
        t_powder_all_days(DATA)
    if a.only in ('', 'noise_class'):
        t_noise_class()
