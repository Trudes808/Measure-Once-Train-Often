"""Build the CMAT channel library from the 2026-11-07 POWDER sounding captures (powder_1107_cleaned/sounding_ofdm).

Each sounding file is (15, 38400) at 30.72 MS/s, one complete OFDM_x50_peak frame per row, sent at TX gain 80 dB,
common CFO removed and frame-aligned by the dataset's cleaner (gain and initial phase kept). Same receiver as the
other libraries (experiments/common/ofdm_sounding.py): LS over the 13 known symbols of every frame, CIR taps outside
[-16, 256) samples zeroed, unit mean power, saved in CMAT's format
(<out>/all/chanEst_<tx>_to_<rx>_cap<c>_f<frame>.mat, key 'chanEstCurrent', (1200, 1) complex128).

Only estimates with denoised SNR >= --min_snr_db are kept. Subsets (copies: the drive is NTFS):
  x310_link/   Moran B210 -> USTAR rooftop X310
  b210_links/  EBC B210 <-> Guesthouse B210 (both directions)
index.csv lists every estimate with its link, capture, frame, estimate SNR, delay spread, |H| spread and common phase.
"""
import argparse, glob, os, re, shutil
import numpy as np
import pandas as pd
import scipy.io as sio
from p1107_common import DATA, CHANNELS, TX_FRAME_FILE, LINKS
from ofdm_sounding import tx_symbol_spectra, ls_channel_frame, denoise_channel, frame_noise_var, rms_delay_spread_ns

SUBSET = {'moran->ustar_roof': 'x310_link', 'ebc->guesthouse': 'b210_links', 'guesthouse->ebc': 'b210_links'}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=CHANNELS)
    ap.add_argument('--min_snr_db', type=float, default=10.0, help='minimum denoised estimate SNR')
    a = ap.parse_args()

    XS = tx_symbol_spectra(np.fromfile(TX_FRAME_FILE, dtype=np.complex64).astype(np.complex128))
    frames = pd.read_csv(os.path.join(DATA, 'metadata/sounding_frames.csv'))
    for d in ['all'] + sorted(set(SUBSET.values())):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
        for f in os.listdir(os.path.join(a.out, d)):
            os.remove(os.path.join(a.out, d, f))

    rows = []
    for fn in sorted(glob.glob(os.path.join(DATA, 'sounding_ofdm/tx_gain_80dB/sounding_ofdm_*_capture?.npy'))):
        tag, cap = re.match(r'sounding_ofdm_(.+)_g80_ofdm_capture(\d+)\.npy', os.path.basename(fn)).groups()
        link = LINKS[tag]
        F = np.load(fn).astype(np.complex128)
        fm = frames[frames.file == os.path.relpath(fn, DATA)].sort_values('frame_index')
        assert len(fm) == len(F) and fm.reference_detected.all()
        nv = frame_noise_var(F)
        wb_snr = 10 * np.log10(max(np.mean(np.abs(F) ** 2) / nv - 1, 1e-3))
        snrs = []
        for i in range(len(F)):
            Hd, snr_raw, snr_dn = denoise_channel(ls_channel_frame(F[i], 0, XS))
            Hd = Hd / np.sqrt(np.mean(np.abs(Hd) ** 2))
            name = f'chanEst_{tag}_cap{cap}_f{i:02d}.mat'
            ok = snr_dn >= a.min_snr_db
            if ok:
                sio.savemat(os.path.join(a.out, 'all', name), {'chanEstCurrent': Hd.reshape(-1, 1)})
                shutil.copyfile(os.path.join(a.out, 'all', name), os.path.join(a.out, SUBSET[link], name))
            tx, rx = link.split('->')
            rows.append(dict(file=name, link=link, tx=tx, rx=rx, subset=SUBSET[link], capture=int(cap), frame=i,
                             used=ok, reference_rho=round(float(fm.reference_rho.iloc[i]), 4),
                             snr_raw_db=round(snr_raw, 2), snr_db=round(snr_dn, 2),
                             rms_delay_ns=round(rms_delay_spread_ns(Hd), 1),
                             std_absH_db=round(float(np.std(20 * np.log10(np.abs(Hd)))), 2),
                             phase_deg=round(float(np.degrees(np.angle(np.mean(Hd)))), 1),
                             noise_floor_db=round(10 * np.log10(nv), 2), header_wb_snr_db=round(wb_snr, 2)))
            snrs.append(snr_dn)
        print(f'{link:18s} capture {cap}: {len(snrs)} estimates, est SNR median {np.median(snrs):5.1f} dB, '
              f'header wideband SNR {wb_snr:5.1f} dB', flush=True)
    idx = pd.DataFrame(rows)
    idx.to_csv(os.path.join(a.out, 'index.csv'), index=False)
    print(idx[idx.used].groupby('subset').size().to_dict(), 'estimates per subset;', int(idx.used.sum()), 'in all/')
