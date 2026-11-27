"""Extract a CMAT channel library from the POWDER OFDM sounding captures.

For every capture with a detectable OFDM signal: CFO correction and frame sync (powder_common.sync_capture),
then one channel estimate per full frame. Each estimate is saved in the format CMAT
(preprocessing/TPrime_dataset.py) reads, <out>/all/chanEst_NNNNNN.mat with key 'chanEstCurrent' and shape
(1200, 1) complex128: 1200 used subcarriers at 15 kHz, ascending frequency, DC excluded.

Estimator (see README for why it differs from the MATLAB receiver used for HCRO):
  * LS over all 13 known symbols of the frame, not just the reference symbol (--estimator ref gives the
    MATLAB-equivalent reference-symbol-only estimate);
  * delay-domain denoising: CIR taps outside [-16, 256) samples are zeroed (the measured delay spread is < ~150
    samples), unless --no_denoise;
  * each estimate is scaled to unit mean power (CMAT is insensitive to the channel's absolute gain because AWGN
    is added relative to the post-channel signal power and every window is RMS-normalised).

Split: estimates from --train_variant sessions with denoised SNR >= --min_snr_db go to <out>/train (the CMAT
training library); those from the other variant go to <out>/heldout (used only to emulate test channels).
Split folders hold symlinks into <out>/all. index.csv lists every estimate.
"""
import argparse, csv, os
import numpy as np
import scipy.io as sio
from powder_common import (EXP, DETECT_CORR, FRAME, list_captures, load_capture, sync_capture, frame_noise_var,
                           tx_frame, tx_symbol_spectra, ls_channel_frame, ls_channel_ref, denoise_channel)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(EXP, 'data/POWDER_CHANNELS'))
    ap.add_argument('--estimator', choices=['frame', 'ref'], default='frame')
    ap.add_argument('--no_denoise', action='store_true')
    ap.add_argument('--train_variant', default='peaknorm', choices=['peaknorm', 'normal'])
    ap.add_argument('--min_snr_db', type=float, default=10.0, help='minimum estimate SNR for the train/heldout sets')
    a = ap.parse_args()

    x = tx_frame()
    XS = tx_symbol_spectra(x)
    est = ls_channel_frame if a.estimator == 'frame' else ls_channel_ref
    for d in ('all', 'train', 'heldout'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
        for f in os.listdir(os.path.join(a.out, d)):
            os.remove(os.path.join(a.out, d, f))

    rows, n = [], 0
    for c in list_captures():
        s = sync_capture(load_capture(c['path']), x)
        if s['corr'] < DETECT_CORR:
            print(f"{c['session']:40s} {c['link']:18s} rep{c['rep']}: no signal (corr {s['corr']:.3f})")
            continue
        nv = frame_noise_var(s['r'], s['starts'])
        snrs = []
        for fi, st in enumerate(s['starts']):
            H = est(s['r'], st, XS)
            Hd, snr_raw, snr_dn = denoise_channel(H)
            if a.no_denoise:
                Hd, snr_dn = H, snr_raw
            Hd = Hd / np.sqrt(np.mean(np.abs(Hd) ** 2))
            n += 1
            fn = f'chanEst_{n:06d}.mat'
            sio.savemat(os.path.join(a.out, 'all', fn), {'chanEstCurrent': Hd.reshape(-1, 1).astype(np.complex128)})
            split = ('train' if c['variant'] == a.train_variant else 'heldout') if snr_dn >= a.min_snr_db else ''
            if split:
                os.symlink(os.path.join('..', 'all', fn), os.path.join(a.out, split, fn))
            rows.append(dict(file=fn, split=split, session=c['session'], variant=c['variant'], tx=c['tx'], rx=c['rx'],
                             link=c['link'], rep=c['rep'], frame=fi, frame_start=st, cfo_hz=round(s['cfo_hz'], 2),
                             corr=round(s['corr'], 4), noise_floor_db=round(10 * np.log10(nv), 3),
                             snr_raw_db=round(snr_raw, 2), snr_db=round(snr_dn, 2)))
            snrs.append(snr_dn)
        print(f"{c['session']:40s} {c['link']:18s} rep{c['rep']}: {len(snrs)} frames, est SNR median "
              f"{np.median(snrs):5.1f} dB, cfo {s['cfo_hz']:7.1f} Hz, floor {10*np.log10(nv):6.2f} dB", flush=True)

    with open(os.path.join(a.out, 'index.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for sp in ('train', 'heldout'):
        r = [q for q in rows if q['split'] == sp]
        links = sorted({q['link'] for q in r})
        print(f'{sp}: {len(r)} estimates from {len({(q["session"], q["link"], q["rep"]) for q in r})} captures, links {links}')
