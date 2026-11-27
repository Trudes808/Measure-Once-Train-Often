"""Assemble the POWDER CMAT channel library in /mnt/hdd/CMAT_channels/POWDER.

The estimates come from the 2026-10-09 Shout OFDM sounding captures (/mnt/hdd/waveform_datasets/POWDER_sounding_2026-10-09, formerly /mnt/ssd/Pdata_10.9/data), extracted by
experiments/powder_cmat/extract_powder_channels.py with the same receiver as the InH library: LS over the 13 known
symbols, CIR taps outside [-16, 256) zeroed, unit mean power. Estimates with denoised SNR >= --min_snr_db are
copied (not linked: the drive is NTFS) into all/, plus per-transmitter subsets moran_tx/ and ustar_tx/.
"""
import argparse, os, shutil
import pandas as pd

SRC = '/home/sat3737/Measure-Once-Train-Often/experiments/powder_cmat/data/POWDER_CHANNELS'

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/mnt/hdd/CMAT_channels/POWDER')
    ap.add_argument('--min_snr_db', type=float, default=10.0)
    a = ap.parse_args()
    idx = pd.read_csv(os.path.join(SRC, 'index.csv'))
    keep = idx[idx.snr_db >= a.min_snr_db].drop(columns=['split']).copy()
    keep['subset'] = keep.tx + '_tx'
    for d in ['all', 'moran_tx', 'ustar_tx']:
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
        for f in os.listdir(os.path.join(a.out, d)):
            os.remove(os.path.join(a.out, d, f))
    for r in keep.itertuples():
        shutil.copyfile(os.path.join(SRC, 'all', r.file), os.path.join(a.out, 'all', r.file))
        shutil.copyfile(os.path.join(SRC, 'all', r.file), os.path.join(a.out, r.subset, r.file))
    keep.to_csv(os.path.join(a.out, 'index.csv'), index=False)
    print(keep.groupby(['subset', 'link', 'variant']).size().to_string())
    print(len(keep), 'estimates')
