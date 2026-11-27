"""How much of each waveform changes between packages A and B.

Every B taste copies the parameters of a release (package A) taste, its 'release_twin' in the TX schedule, but
draws its payload and other random choices from an independent per-taste RNG (realization_seed 20001+).
For each B taste whose twin has the same parameters, the two source arrays are compared sample by sample:
  * one complex gain c is fitted, RANSAC-style, so that b = c * a on as many samples as possible (the generators
    also draw a random global carrier phase);
  * fixed samples: |b - c a| <= 1e-3 * RMS, i.e. identical up to that gain. Counted over samples where either
    array holds signal, so padding and radar dead time are excluded;
  * changed energy: sum|b - c a|^2 / (sum|b|^2 + sum|c a|^2). For independent payloads this is the payload-dependent
    share of the energy: 1 for a fully random waveform, and the data share for OFDM symbols whose pilots are fixed.
    Every time-domain sample of such a symbol changes, but only part of its energy does;
  * fixed energy: share of the waveform's energy on the identical samples;
  * leading fixed: duration of the identical stretch at the start of the signal (preamble/sync).
  * fixed in long runs: identical samples in stretches of at least 10 us. Preambles, headers and pilot-only
    symbols form long runs, while random symbols that happen to agree mostly form short ones (but see the README:
    CPFSK phase coincidences and NB-IoT single-tone symbols can also give long chance runs).
A twin marked '(parameters differ)' is replaced by a release taste with exactly the same parameters when one
exists. LoRa has none, but its preamble (upchirps, sync word, SFD) depends only on bandwidth, spreading factor and
preamble length. So each B LoRa taste's leading section is compared with a release taste sharing those three, and
its fixed share is that preamble's fraction of the B packet. Where no release taste shares them, the preamble is
taken from the LoRa frame formula, (preamble + 4.25) * 2^SF / BW. That formula matches all three measured LoRa
preambles to within 0.1%. Anything else unmatched is listed but not compared.
Also writes results/ab_payload_overlap_by_class.csv, which adds the package A / B recall of the baseline and CMAT
models (eval_inh.py predictions) to the per-class shares: over all tastes, and over twin pairs only (the B tastes
with a same-parameter listed twin, against those twins), which removes the difference in taste selection.
Output: results/ab_payload_overlap.csv (per B taste) and a per-class summary on stdout.
"""
import csv, io, os
import numpy as np
import pandas as pd
from inh_common import EXP, LIB, CLASSES, load_source

TOL = 1e-3


def read_schedule():
    with open(os.path.join(LIB, 'InH-ota/ota_schedule.csv')) as f:
        lines = [l for l in f if not l.startswith('#')]
    d = pd.read_csv(io.StringIO(''.join(lines)), dtype=str)
    return d[d.segment == 'taste']


def compare(a, b, fs, rng):
    a = a / np.sqrt(np.mean(np.abs(a[a != 0]) ** 2))
    b = b / np.sqrt(np.mean(np.abs(b[b != 0]) ** 2))
    sig = (np.abs(a) > 1e-3) | (np.abs(b) > 1e-3)
    idx = np.flatnonzero(sig)
    strong = idx[np.abs(a[idx]) > 0.3]
    best_c, best_n = 1.0, -1
    for n in rng.choice(strong, min(400, len(strong)), replace=False):
        c = b[n] / a[n]
        k = np.count_nonzero(np.abs(b[idx] - c * a[idx]) <= TOL)
        if k > best_n:
            best_c, best_n = c, k
    fixed = sig & (np.abs(b - best_c * a) <= TOL)
    if fixed.sum() >= max(32, 0.005 * sig.sum()):    # refine the gain by least squares on the identical samples
        c = np.vdot(a[fixed], b[fixed]) / np.vdot(a[fixed], a[fixed])
        fixed = sig & (np.abs(b - c * a) <= TOL)
    else:                                             # nothing in common: no fixed part, LS gain over everything
        c = np.vdot(a[sig], b[sig]) / np.vdot(a[sig], a[sig])
        fixed = np.zeros_like(sig)
    best_c = c
    e = np.abs(b - best_c * a) ** 2
    changed = e[sig].sum() / (np.sum(np.abs(b[sig]) ** 2) + np.sum(np.abs(best_c * a[sig]) ** 2))
    fixed_energy = np.sum(np.abs(a[fixed]) ** 2) / np.sum(np.abs(a[sig]) ** 2)
    d = np.diff(np.r_[0, fixed.astype(int), 0])
    run = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
    long_runs = run[run >= 10e-6 * fs].sum() / sig.sum()
    # identical stretch from the first signal sample: ends where a 16-sample block is less than half fixed
    f = fixed[idx[0]:]
    blk = np.convolve(f.astype(float), np.ones(16) / 16, mode='valid')
    lead = np.argmax(blk < 0.5) if np.any(blk < 0.5) else len(f)
    return dict(fixed_pct=100 * fixed[sig].mean(), fixed_long_pct=100 * long_runs, fixed_energy_pct=100 * fixed_energy,
                changed_energy_pct=100 * changed,
                leading_fixed_us=1e6 * lead / fs, gain_abs=abs(best_c), gain_deg=np.degrees(np.angle(best_c)))


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    s = read_schedule()
    A = s[s.package == 'A'].drop_duplicates('taste_id').set_index('taste_id')
    rows = []
    for r in s[s.package == 'B'].drop_duplicates('taste_id').itertuples():
        twin, differs = r.release_twin.split(' ')[0], '(parameters differ)' in r.release_twin
        match = 'listed twin'
        if differs:   # look for a release taste with exactly the same parameters and length
            same = A[(A.class_name == r.class_name) & (A.taste_params == r.taste_params) & (A.N == r.N)]
            twin, match = (same.index[0], 'same parameters') if len(same) else (twin, 'none')
        row = dict(class_name=r.class_name, b_taste=r.taste_id, a_twin=twin, match=match, fs_hz=float(r.native_fs_hz),
                   N=int(r.N), natural=int(r.natural_num_samples), b_params=r.taste_params, a_params=A.loc[twin, 'taste_params'])
        if match != 'none':
            a, _ = load_source(A.loc[twin, 'source_file'])
            b, fs = load_source(r.source_file)
            if len(a) == len(b):
                row.update(compare(a, b, fs, rng))
            else:
                row['note'] = f'length differs ({len(a)} vs {len(b)})'
        elif r.class_name == 'LoRa':
            key = lambda p: tuple(x for x in p.split('; ') if x.split('=')[0] in
                                  ('bandwidth_hz', 'spreading_factor', 'preamble_symbols'))
            same = [t for t, q in A[A.class_name == 'LoRa'].iterrows()
                    if key(q.taste_params) == key(r.taste_params) and float(q.native_fs_hz) == float(r.native_fs_hz)]
            fs = float(r.native_fs_hz)
            if same:
                a, _ = load_source(A.loc[same[0], 'source_file'])
                b, _ = load_source(r.source_file)
                n = min(len(a), len(b))
                lead, twin, match = compare(a[:n], b[:n], fs, rng)['leading_fixed_us'], same[0], 'same preamble'
            else:
                p = dict(x.split('=') for x in r.taste_params.split('; '))
                lead = 1e6 * (int(p['preamble_symbols']) + 4.25) * 2 ** int(p['spreading_factor']) / float(p['bandwidth_hz'])
                twin, match = '', 'LoRa frame formula'
            row.update(a_twin=twin, match=match, leading_fixed_us=lead,
                       fixed_pct=100 * min(1.0, lead * 1e-6 * fs / int(r.natural_num_samples)))
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(EXP, 'results/ab_payload_overlap.csv'), index=False)

    g = d.groupby('class_name').agg(compared=('fixed_pct', 'count'), not_compared=('fixed_pct', lambda x: x.isna().sum()),
                                    fixed_pct=('fixed_pct', 'mean'), fixed_long_pct=('fixed_long_pct', 'mean'),
                                    fixed_energy_pct=('fixed_energy_pct', 'mean'),
                                    changed_energy_pct=('changed_energy_pct', 'mean'),
                                    leading_fixed_us=('leading_fixed_us', 'median'))
    g = g.reindex([c for c in CLASSES if c in g.index])
    # recall on the real windows: all tastes, and only the B tastes with a same-parameter listed twin vs those twins
    meta = np.load(os.path.join(EXP, 'results/test_meta.npz'))
    for m in ('inh_baseline', 'inh_cmat'):
        P = np.load(os.path.join(EXP, f'results/preds_{m}.npz'))
        for pkg in 'AB':
            y, p = meta[f'{pkg}_y'], P[f'real_{pkg}_p']
            g[f'{m}_recall_{pkg}'] = [100 * np.mean(p[y == CLASSES.index(c)] == CLASSES.index(c)) for c in g.index]
        for pkg, col in (('A', 'a_twin'), ('B', 'b_taste')):
            vals = []
            for c in g.index:
                i, tw = CLASSES.index(c), d[(d.class_name == c) & (d.match == 'listed twin')][col]
                mk = np.isin(meta[f'{pkg}_taste'], tw) & (meta[f'{pkg}_y'] == i)
                vals.append(100 * np.mean(P[f'real_{pkg}_p'][mk] == i) if mk.any() else np.nan)
            g[f'{m}_recall_{pkg}_twins'] = vals
    g.to_csv(os.path.join(EXP, 'results/ab_payload_overlap_by_class.csv'))
    pd.set_option('display.width', 250)
    print(g.round(1).to_string())
