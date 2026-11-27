"""Evaluate T-PRIME checkpoints on the POWDER experiment's test sets.

  val_clean / val_awgn        synthetic validation split (no noise / AWGN 5-30 dB)
  val_cmat_powder             validation split through the POWDER training channels (CMAT's own augmentation)
  val_cmatphys_powder         the same with --chan_mapping physical
  emulated (chan / awgn)      six classes through held-out measured POWDER channels (make_emulated_set.py) and the
                              same crops with AWGN only, per SNR on the grid
  powder_real                 over-the-air POWDER OFDM windows (make_powder_real_set.py), by SNR / link / capture
  hcro_real                   the HCRO X410 real test set (cross-site check; same set as t-prime-ext results/hcro_final)

Every window goes through the training preprocessing (eval_tprime.real_obs, which is self-checked there
against the dataset path). Models: powder runs by name (checkpoints/<name>), HCRO runs as hcro:<name>.
"""
import argparse, json, os, sys
import numpy as np
import torch
from powder_common import EXP, TPRIME

sys.path.insert(0, os.path.join(TPRIME, 'cmat_hcro'))
import eval_tprime as et  # noqa: E402  (also puts t-prime-ext and TPrime_transformer on sys.path)
from eval_tprime import real_obs, predict, eval_val, summarize, chan2sequence  # noqa: E402
from preprocessing.TPrime_dataset import TPrimeDataset_Transformer  # noqa: E402
from model_transformer import TransformerModel  # noqa: E402

PROTOCOLS = et.PROTOCOLS  # ['5GNR', 'LoRa', 'Nbiot', 'OFDM', 'ssm', 'Zigbee']
SLICE, SEQ = et.SLICE, et.SEQ
OFDM = PROTOCOLS.index('OFDM')


def make_val_ds(syn_dir, postfix, chans, channel_aug, awgn=True, mapping='cmat'):
    return TPrimeDataset_Transformer(
        protocols=PROTOCOLS, ds_type='test', file_postfix=postfix, ds_path=syn_dir, snr_dbs=['30'], seq_len=SEQ,
        slice_len=SLICE, slice_overlap_ratio=et.OVERLAP_RATIO, raw_data_ratio=1.0, override_gen_map=False,
        apply_wchannel=None, transform=chan2sequence, channel_path=chans, use_channel_aug=channel_aug,
        use_sota=awgn, sota_type='awgn', use_cfo=False, max_cfo=2000, apply_noise=awgn, chan_mapping=mapping)


def load_model(name, dev):
    path = (os.path.join(TPRIME, 'checkpoints/hcro', name[5:]) if name.startswith('hcro:')
            else os.path.join(EXP, 'checkpoints', name))
    ck = torch.load(os.path.join(path, 'modelNone_30_sm.pt'), map_location=dev)
    m = TransformerModel(classes=len(PROTOCOLS), d_model=2 * SLICE, seq_len=SEQ, nlayers=6, use_pos=True)
    m.load_state_dict(ck['model_state_dict'])
    return m.to(dev).eval(), {'best_val_loss_during_training': float(ck['loss']), 'best_epoch': ck.get('epoch')}


def acc_by(y, p, keys):
    return {str(k): {'n': int((keys == k).sum()), 'acc': float((y[keys == k] == p[keys == k]).mean())}
            for k in np.unique(keys)}


def pred_dist(p):
    return {c: float((p == i).mean()) for i, c in enumerate(PROTOCOLS)} if len(p) else {}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['powder_baseline', 'powder_cmat', 'powder_cmatphys',
                                                    'powder_lowsnr_baseline', 'powder_lowsnr_cmat',
                                                    'powder_lowsnr_cmatphys', 'hcro:ssmfix_baseline',
                                                    'hcro:ssmfix_shiftfix_cmat'])
    ap.add_argument('--syn_dir', default=os.path.join(EXP, 'data/POWDER_SYNTH'))
    ap.add_argument('--val_tag', default='powder_', help='run-name prefix whose split pickles define the val split')
    ap.add_argument('--chans', default=os.path.join(EXP, 'data/POWDER_CHANNELS/train'))
    ap.add_argument('--emulated', default=os.path.join(EXP, 'data/POWDER_EMULATED/emulated.npz'))
    ap.add_argument('--real_dir', default=os.path.join(EXP, 'data/POWDER_REAL'))
    ap.add_argument('--hcro_real_dir', default=os.path.join(TPRIME, 'data/HCRO_REAL_OOD'))
    ap.add_argument('--out', default=os.path.join(EXP, 'results'))
    ap.add_argument('--snr_bins', nargs='+', type=float, default=[-100, -10, -5, 0, 5, 10, 100])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    val_sets = {'val_clean': make_val_ds(a.syn_dir, a.val_tag + 'baseline', a.chans, False, awgn=False),
                'val_awgn': make_val_ds(a.syn_dir, a.val_tag + 'baseline', a.chans, False),
                'val_cmat_powder': make_val_ds(a.syn_dir, a.val_tag + 'cmat', a.chans, True),
                'val_cmatphys_powder': make_val_ds(a.syn_dir, a.val_tag + 'cmat', a.chans, True, mapping='physical')}
    ref = val_sets['val_clean']  # supplies rms_normalize / window offsets / retrieve_obs for raw windows

    em = np.load(a.emulated)
    Xe_c, nrep = real_obs(em['x_chan'], ref)
    Xe_a, _ = real_obs(em['x_awgn'], ref)
    ye, se, le = (np.repeat(em[k], nrep) for k in ('label', 'snr_db', 'link'))
    print(f'emulated: {len(ye)} observations per variant', flush=True)

    rd = np.load(os.path.join(a.real_dir, 'OFDM.npz'))
    Xr, nrep = real_obs(rd['x'], ref)
    rt = {k: np.repeat(rd[k], nrep) for k in ('snr_db', 'fname', 'link', 'variant', 'link_status')}
    print(f'POWDER real OFDM: {len(Xr)} observations', flush=True)

    hc = {}
    for c in PROTOCOLS:
        d = np.load(os.path.join(a.hcro_real_dir, f'{c}.npz'))
        X, nrep = real_obs(d['x'], ref)
        hc[c] = dict(X=X, snr=np.repeat(d['snr_db'], nrep))
    yh = np.concatenate([np.full(len(hc[c]['X']), i) for i, c in enumerate(PROTOCOLS)])
    sh = np.concatenate([hc[c]['snr'] for c in PROTOCOLS])
    Xh = np.concatenate([hc[c]['X'] for c in PROTOCOLS])
    print(f'HCRO real: {len(Xh)} observations', flush=True)

    bins = list(zip(a.snr_bins[:-1], a.snr_bins[1:]))
    results = {}
    for m in a.models:
        model, R = load_model(m, dev)
        save = {}
        for vn, ds in val_sets.items():
            y, p = eval_val(model, ds, dev)
            R[vn] = summarize(y, p)
            save[f'{vn}_y'], save[f'{vn}_p'] = y, p
            print(f'[{m}] {vn}: acc {R[vn]["acc"]:.4f}', flush=True)

        for var, X in (('chan', Xe_c), ('awgn', Xe_a)):
            p = predict(model, X, dev)
            save[f'em_{var}_p'] = p
            R[f'emulated_{var}'] = {
                'by_snr': {f'{s:g}': summarize(ye[se == s], p[se == s]) for s in np.unique(se)},
                'by_link_snr_ge_0': acc_by(ye[se >= 0], p[se >= 0], le[se >= 0]) if var == 'chan' else None}
        print(f'[{m}] emulated chan/awgn acc @10 dB: {R["emulated_chan"]["by_snr"]["10"]["acc"]:.4f} / '
              f'{R["emulated_awgn"]["by_snr"]["10"]["acc"]:.4f}', flush=True)

        p = predict(model, Xr, dev)
        y = np.full(len(p), OFDM)
        s = rt['snr_db']
        save['real_p'] = p
        Rr = {'all': {'n': len(p), 'acc': float((p == OFDM).mean()), 'pred_dist': pred_dist(p)}}
        for t in (0, 5):
            mk = s >= t
            Rr[f'snr_ge_{t}dB'] = {'n': int(mk.sum()), 'acc': float((p[mk] == OFDM).mean()), 'pred_dist': pred_dist(p[mk])}
        Rr['by_snr'] = {f'[{lo:g},{hi:g})': {'n': int(((s >= lo) & (s < hi)).sum()),
                                              'acc': float((p[(s >= lo) & (s < hi)] == OFDM).mean())}
                        for lo, hi in bins if ((s >= lo) & (s < hi)).any()}
        Rr['by_capture'] = {fn: {'n': int((rt['fname'] == fn).sum()), 'acc': float((p[rt['fname'] == fn] == OFDM).mean()),
                                 'median_snr_db': float(np.median(s[rt['fname'] == fn])),
                                 'pred_dist': pred_dist(p[rt['fname'] == fn])} for fn in np.unique(rt['fname'])}
        Rr['by_link_status_snr_ge_0'] = acc_by(y[s >= 0], p[s >= 0], rt['link_status'][s >= 0])
        R['powder_real'] = Rr
        print(f'[{m}] POWDER real OFDM: acc {Rr["all"]["acc"]:.4f} | SNR>=0 {Rr["snr_ge_0dB"]["acc"]:.4f} | '
              f'SNR>=5 {Rr["snr_ge_5dB"]["acc"]:.4f}', flush=True)

        p = predict(model, Xh, dev)
        save['hcro_p'] = p
        R['hcro_real_all'] = summarize(yh, p)
        R['hcro_real_snr_ge_5dB'] = summarize(yh[sh >= 5], p[sh >= 5])
        R['hcro_real_by_snr'] = {f'[{lo:g},{hi:g})': {'n': int(((sh >= lo) & (sh < hi)).sum()),
                                                      'acc': float((yh[(sh >= lo) & (sh < hi)] == p[(sh >= lo) & (sh < hi)]).mean())}
                                 for lo, hi in [(-100, -5), (-5, 0), (0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 100)]
                                 if ((sh >= lo) & (sh < hi)).any()}
        print(f'[{m}] HCRO real: acc {R["hcro_real_all"]["acc"]:.4f} | SNR>=5dB acc '
              f'{R["hcro_real_snr_ge_5dB"]["acc"]:.4f} bal {R["hcro_real_snr_ge_5dB"]["balanced_acc"]:.4f}', flush=True)
        np.savez(os.path.join(a.out, f'preds_{m.replace(":", "_")}.npz'), **save)
        results[m] = R

    np.savez(os.path.join(a.out, 'test_meta.npz'), em_y=ye, em_snr=se, em_link=le, real_snr=rt['snr_db'],
             real_fname=rt['fname'], real_link=rt['link'], real_variant=rt['variant'],
             real_link_status=rt['link_status'], hcro_y=yh, hcro_snr=sh, classes=np.array(PROTOCOLS))
    json.dump(results, open(os.path.join(a.out, 'results.json'), 'w'), indent=1)
    print('wrote', os.path.join(a.out, 'results.json'))
