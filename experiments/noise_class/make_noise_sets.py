"""Noise windows for the 33-class models: a training noise class and a noise test set per over-the-air test set.

Real noise (nz_common): 1024-sample windows of the cleaned arrays whose aligned source is exactly zero throughout, with
a guard on both sides. They hold receiver noise, the receiver's spurs and whatever else was on the air, at the host
taste's native sample rate and through the same cleaning pipeline as the signal windows.

1. Every cleaned array of every 32-class test set is scanned; up to as many non-overlapping silent windows are kept per
   array as signal windows were drawn from it (6 for InH package A, 24 for package B, 8 for POWDER).
2. Power gate. The cleaning pipeline restores each taste's source amplitude scale, so the noise power of an array
   carries its taste's active RMS. With that removed, the silent windows of one capture at one sample rate agree to a
   fraction of a dB. A window more than TOL_DB above its group's median is dropped (an interference burst, or signal
   from a cut that is not where the schedule puts it). The group is (test set, capture, sample rate) when it holds at
   least 3 arrays, and otherwise a capture offset plus a per-rate term fitted over the whole test set.
3. Captures are split as the HCRO noise class was. Within each test set the captures that hold silent windows are put
   in natural name order and every third one (the 1st, 4th, ...) feeds the training noise class. The other captures
   feed the noise test windows, so no capture gives noise to both.
4. Training noise class, <synth>/noise: --n_real real windows (an equal share per campaign, and within a campaign per
   test set) plus --n_synth synthetic complex white Gaussian windows, saved like the other classes ('waveform'
   (1024, 1) complex128 at unit RMS, 'fs', 'taste'). The other 32 class folders are links to the InH synthetic set.
5. Noise test windows, <real>/noise_<env>_<set>.npz: as many as the average waveform class of that test set has
   (x, label = 32, capture, host_class, fname, fs, start, tx_gain, sinr_db = NaN: noise has no SINR).
An index of every selected window goes to <real>/noise_windows.csv and a per-set summary to results/noise_sets.csv.
"""
import argparse, os, re
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import scipy.io as sio
from nz_common import (EXP, SYNTH, REAL, INH_SYNTH, SETS, CLASSES, CLASSES32, NOISE, WIN, arrays, load_source,
                       silent_window_starts)

PER_ARRAY = {'A': 6, 'B': 24}   # windows per array, as the signal test sets drew them; every POWDER set used 8
TOL_DB = 1.5
TRAIN_EVERY = 3


def scan(job):
    r, seed, k = job
    y = np.load(os.path.join(r['root'], r['file']), mmap_mode='r').reshape(-1)
    s, fs = load_source(r['source_waveform'])
    st = silent_window_starts(len(y), s, fs)
    if len(st) == 0:
        return None
    rng = np.random.default_rng(seed)
    pick = []
    for p in rng.permutation(st):
        if all(abs(p - q) >= WIN for q in pick):
            pick.append(int(p))
            if len(pick) == k:
                break
    pick.sort()
    x = np.stack([np.asarray(y[p:p + WIN]) for p in pick]).astype(np.complex64)
    a = np.abs(s)
    scale_db = 10 * np.log10(np.mean(a[a > 0] ** 2))     # the taste's active RMS, which the cleaned array carries
    pw_db = 10 * np.log10(np.mean(np.abs(x.astype(np.complex128)) ** 2, 1)) - scale_db
    return dict(x=x, start=np.array(pick), fs=fs, pw_db=pw_db, n_silent=len(st))


def natural(name):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--synth', default=SYNTH)
    ap.add_argument('--real', default=REAL)
    ap.add_argument('--n_real', type=int, default=2000, help='real noise windows in the training class')
    ap.add_argument('--n_synth', type=int, default=2000, help='synthetic white Gaussian windows in the training class')
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    A = arrays()
    A['k'] = A['set'].map(PER_ARRAY).fillna(8).astype(int)
    jobs = [(r, a.seed * 1000003 + i, r['k']) for i, r in enumerate(A.to_dict('records'))]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(scan, jobs, chunksize=32))
    print(f'scanned {len(A)} arrays; {sum(r is not None for r in res)} hold silent windows', flush=True)

    # one row per candidate window
    rows, X = [], []
    for r, o in zip(A.to_dict('records'), res):
        if o is None:
            continue
        for j in range(len(o['start'])):
            rows.append(dict(env=r['env'], set=r['set'], capture=r['capture'], host_class=r['class_name'], fname=r['file'],
                             fs=o['fs'], start=int(o['start'][j]), tx_gain=r['tx_gain'], pw_db=float(o['pw_db'][j])))
        X.append(o['x'])
    W = pd.DataFrame(rows)
    X = np.concatenate(X)

    # power gate
    key = [W.env, W['set']]
    W['shape'] = 0.0
    for _ in range(4):   # capture offset + per-rate term (median polish), for the groups too small to stand alone
        W['off'] = (W.pw_db - W['shape']).groupby(key + [W.capture]).transform('median')
        W['shape'] = (W.pw_db - W.off).groupby(key + [W.fs]).transform('median')
    g = W.groupby(['env', 'set', 'capture', 'fs'])
    W['n_arr'] = g.fname.transform('nunique')
    W['dev_db'] = np.where(W.n_arr >= 3, W.pw_db - g.pw_db.transform('median'), W.pw_db - W.off - W['shape'])
    W['ok'] = W.dev_db <= TOL_DB

    # capture roles
    W['role'] = ''
    for (env, st), d in W.groupby(['env', 'set'], sort=False):
        caps = sorted(d.capture.unique(), key=natural)
        W.loc[d.index, 'role'] = np.where(d.capture.isin(caps[::TRAIN_EVERY]), 'train', 'test')

    # selection
    W['use'] = ''
    envs = list(dict.fromkeys(e for e, _ in SETS))
    summary = []
    for (env, st), path in SETS.items():
        d = W[(W.env == env) & (W['set'] == st)]
        n_env_sets = sum(e == env for e, _ in SETS)
        n_train = a.n_real // len(envs) // n_env_sets
        lab = np.load(path)['label']
        n_test = int(round(len(lab) / len(np.unique(lab))))
        tr, te = d[(d.role == 'train') & d.ok], d[(d.role == 'test') & d.ok]
        assert len(tr) >= n_train, f'{env} {st}: only {len(tr)} training noise candidates'
        W.loc[rng.choice(tr.index, n_train, replace=False), 'use'] = 'train'
        W.loc[rng.choice(te.index, min(n_test, len(te)), replace=False), 'use'] = 'test'
        caps = d.groupby('capture').role.first()
        summary.append(dict(env=env, set=st, arrays=int(((A.env == env) & (A['set'] == st)).sum()), arrays_with_silence=d.fname.nunique(),
                            captures_with_silence=len(caps), train_captures=int((caps == 'train').sum()),
                            test_captures=int((caps == 'test').sum()), candidates=len(d),
                            rejected_by_gate=int((~d.ok).sum()), dev_db_std=float(d.dev_db[d.ok].std()),
                            train_candidates=len(tr), train_windows=n_train, test_candidates=len(te),
                            test_windows_wanted=n_test, test_windows=min(n_test, len(te)),
                            train_capture_names=' '.join(sorted(caps.index[caps == 'train'], key=natural))))
        print(f'{env:5s} {st:6s}: {len(d):6d} candidates in {len(caps):3d} captures ({(caps == "train").sum()} train), '
              f'{(~d.ok).sum():4d} over the gate; train {n_train} of {len(tr)}, test {min(n_test, len(te))} of {len(te)} '
              f'(wanted {n_test})', flush=True)

    # training set: links for the 32 waveform classes, noise/ with real + synthetic windows
    os.makedirs(a.synth, exist_ok=True)
    for c in CLASSES32:
        dst = os.path.join(a.synth, c)
        if not os.path.islink(dst):
            os.symlink(os.path.join(os.path.abspath(INH_SYNTH), c), dst)
    out = os.path.join(a.synth, NOISE)
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        os.remove(os.path.join(out, f))
    tr = W[W.use == 'train']
    for i, (ix, r) in enumerate(tr.iterrows()):
        x = X[ix].astype(np.complex128)
        sio.savemat(os.path.join(out, f'real_{i:05d}.mat'),
                    {'waveform': (x / np.sqrt(np.mean(np.abs(x) ** 2))).reshape(WIN, 1), 'fs': r.fs,
                     'taste': f'{r.env}/{r["set"]}/{r.fname}@{r.start}'})
    for i in range(a.n_synth):
        x = (rng.standard_normal(WIN) + 1j * rng.standard_normal(WIN)) / np.sqrt(2)
        sio.savemat(os.path.join(out, f'synth_{i:05d}.mat'), {'waveform': x.reshape(WIN, 1), 'fs': 30.72e6,
                                                               'taste': 'synthetic white Gaussian'})
    print(f'training noise class: {len(tr)} real + {a.n_synth} synthetic windows -> {out}')

    # noise test windows
    os.makedirs(a.real, exist_ok=True)
    for env, st in SETS:
        d = W[(W.env == env) & (W['set'] == st) & (W.use == 'test')].sort_values(['capture', 'fname', 'start'])
        np.savez(os.path.join(a.real, f'noise_{env}_{st}.npz'), x=X[d.index.to_numpy()], label=np.full(len(d), CLASSES.index(NOISE)),
                 capture=d.capture.to_numpy(str), host_class=d.host_class.to_numpy(str), fname=d.fname.to_numpy(str),
                 fs=d.fs.to_numpy(), start=d.start.to_numpy(), tx_gain=d.tx_gain.to_numpy(),
                 sinr_db=np.full(len(d), np.nan), classes=np.array(CLASSES))
    W[W.use != ''].drop(columns=['shape', 'off']).to_csv(os.path.join(a.real, 'noise_windows.csv'), index=False)
    os.makedirs(os.path.join(EXP, 'results'), exist_ok=True)
    pd.DataFrame(summary).to_csv(os.path.join(EXP, 'results', 'noise_sets.csv'), index=False)
    by_fs = W[W.use != ''].pivot_table(index='fs', columns='use', values='start', aggfunc='count', fill_value=0)
    print(by_fs.to_string())
    print('wrote', a.real)
