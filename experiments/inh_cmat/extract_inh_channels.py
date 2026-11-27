"""Build the CMAT channel library from the InH sounding OFDM headers (InH_cleaned/sounding_ofdm).

Each sounding file is (frames, 38400) at 30.72 MS/s, one complete header frame per row, already CFO-corrected
and frame-aligned (the row starts at the frame start). For every --stride-th frame: LS estimate over the 13
known symbols, CIR taps outside [-16, 256) samples zeroed, scaled to unit mean power, saved in CMAT's format
(<out>/all/chanEst_<run>_<pkg>_<row>.mat, key 'chanEstCurrent', (1200, 1) complex128).

Only estimates with denoised SNR >= --min_snr_db are saved. all/ is the whole-site library; fold_X and fold_Y
hold copies of the files of the runs in inh_common.FOLDS, for leave-runs-out CMAT (copies rather than symlinks:
the library lives on an NTFS drive, /mnt/hdd/CMAT_channels/InH, whose README documents it).
index.csv lists every estimate with its run, package, scenario, estimate SNR, delay spread and the capture's
wideband header SNR (frame-consistency noise floor).
"""
import argparse, glob, os, re, shutil
import numpy as np
import pandas as pd
import scipy.io as sio
from inh_common import CLEANED, CHANNELS, TX_FRAME_FILE, SCENARIO, FOLDS
from ofdm_sounding import (FRAME, tx_symbol_spectra, ls_channel_frame, denoise_channel, frame_noise_var,
                           rms_delay_spread_ns)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=CHANNELS)
    ap.add_argument('--stride', type=int, default=4, help='use every stride-th frame')
    ap.add_argument('--min_snr_db', type=float, default=10.0, help='minimum denoised estimate SNR')
    a = ap.parse_args()

    XS = tx_symbol_spectra(np.fromfile(TX_FRAME_FILE, dtype=np.complex64).astype(np.complex128))
    meta = pd.read_csv(os.path.join(CLEANED, 'metadata/sounding_frames.csv'))
    for d in ['all'] + [f'fold_{k}' for k in FOLDS]:
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
        for f in os.listdir(os.path.join(a.out, d)):
            os.remove(os.path.join(a.out, d, f))

    rows = []
    for fn in sorted(glob.glob(os.path.join(CLEANED, 'sounding_ofdm/sounding_ofdm_*.npy'))):
        pkg, run = re.match(r'sounding_ofdm_([AB])_run(.+)\.npy', os.path.basename(fn)).groups()
        F = np.load(fn).astype(np.complex128)
        m = meta[meta.file == os.path.relpath(fn, CLEANED)].sort_values('row_index')
        orig = m.original_extracted_row.values
        # noise floor from the first 20 contiguous frames
        first = np.flatnonzero(np.diff(orig) != 1)
        nblk = min(20, (first[0] + 1) if len(first) else len(F))
        nv = frame_noise_var(F[:nblk])
        wb_snr = 10 * np.log10(max(np.mean(np.abs(F[:nblk]) ** 2) / nv - 1, 1e-3))
        snrs = []
        for i in range(0, len(F), a.stride):
            H = ls_channel_frame(F[i], 0, XS)
            Hd, snr_raw, snr_dn = denoise_channel(H)
            Hd = Hd / np.sqrt(np.mean(np.abs(Hd) ** 2))
            name = f'chanEst_run{run}_{pkg}_{i:03d}.mat'
            ok = snr_dn >= a.min_snr_db
            fold = next(k for k, v in FOLDS.items() if run in v)
            if ok:
                sio.savemat(os.path.join(a.out, 'all', name), {'chanEstCurrent': Hd.reshape(-1, 1)})
                shutil.copyfile(os.path.join(a.out, 'all', name), os.path.join(a.out, f'fold_{fold}', name))
            rows.append(dict(file=name, run=run, package=pkg, scenario=SCENARIO[run], fold=fold, row=i,
                             original_row=int(orig[i]), used=ok, snr_raw_db=round(snr_raw, 2), snr_db=round(snr_dn, 2),
                             rms_delay_ns=round(rms_delay_spread_ns(Hd), 1),
                             std_absH_db=round(float(np.std(20 * np.log10(np.abs(Hd)))), 2),
                             noise_floor_db=round(10 * np.log10(nv), 2), header_wb_snr_db=round(wb_snr, 2)))
            snrs.append(snr_dn)
        print(f'run {run:4s} {pkg}: {len(snrs)} estimates, est SNR median {np.median(snrs):5.1f} dB, '
              f'header wideband SNR {wb_snr:5.1f} dB', flush=True)
    idx = pd.DataFrame(rows)
    idx.to_csv(os.path.join(a.out, 'index.csv'), index=False)
    print(idx.groupby('fold').used.sum().to_dict(), 'estimates per fold;', int(idx.used.sum()), 'in all/')
