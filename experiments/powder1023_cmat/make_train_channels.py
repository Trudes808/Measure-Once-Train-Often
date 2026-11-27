"""Derived channel folders for two of the training runs (experiment-local, data/):

  data/CHANNELS_1009_1023   the 2026-10-09 POWDER library (other links) plus the 2026-10-23 library: 261 estimates
  data/CHANNELS_1023_RPHASE the 2026-10-23 estimates, each copied with --n_phase uniform random common phases.
                            Every sounding capture holds one common phase across its 15 frames (CFO-corrected, no
                            phase tracking), so the library itself spans only 9 phases; this run separates the
                            measured channel shape from phase diversity (compare inh_phase: flat, random phase).
"""
import argparse, glob, os, shutil
import numpy as np
import scipy.io as sio
from p1023_common import EXP, CHANNELS, CHANNELS_1009

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_phase', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    both = os.path.join(EXP, 'data/CHANNELS_1009_1023')
    rph = os.path.join(EXP, 'data/CHANNELS_1023_RPHASE')
    for d in (both, rph):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    for src, tag in ((CHANNELS_1009, '1009'), (CHANNELS, '1023')):
        for f in sorted(glob.glob(os.path.join(src, 'all', '*.mat'))):
            shutil.copyfile(f, os.path.join(both, f'{tag}_{os.path.basename(f)}'))
    rng = np.random.default_rng(a.seed)
    for f in sorted(glob.glob(os.path.join(CHANNELS, 'all', '*.mat'))):
        H = sio.loadmat(f)['chanEstCurrent']
        for k, ph in enumerate(rng.uniform(-np.pi, np.pi, a.n_phase)):
            sio.savemat(os.path.join(rph, os.path.basename(f)[:-4] + f'_p{k}.mat'), {'chanEstCurrent': H * np.exp(1j * ph)})
    print(len(os.listdir(both)), 'in', both, '|', len(os.listdir(rph)), 'in', rph)
