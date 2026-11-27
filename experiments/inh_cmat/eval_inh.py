"""Evaluate the InH T-PRIME checkpoints.

  val_clean / val_awgn   synthetic validation split (no noise / AWGN 0-30 dB)
  val_cmat               validation split through the measured InH channels (physical native-rate mapping)
  real_A                 over-the-air package-A windows: the training payloads, so the gap is channel + hardware
  real_B                 over-the-air package-B windows: independent payloads (25 classes)

Real windows go through the training preprocessing (eval_tprime.real_obs: RMS-normalise, cut the transformer
observations, interleave I/Q). Accuracy counts every observation, as in the HCRO evaluation.
'inh_cmat_oof' combines the two fold models: each real window is scored by the fold model whose channel library
excludes that window's run, so its channels were never seen in training.
"""
import argparse, json, os, sys
import numpy as np
import torch
from inh_common import EXP, TPRIME, CLASSES, GROUP, FOLDS, CHANNELS

sys.path.insert(0, os.path.join(TPRIME, 'cmat_hcro'))
import eval_tprime as et  # noqa: E402  (puts t-prime-ext and TPrime_transformer on sys.path)
from eval_tprime import real_obs, predict, eval_val, chan2sequence  # noqa: E402
from preprocessing.TPrime_dataset import TPrimeDataset_Transformer  # noqa: E402
from model_transformer import TransformerModel  # noqa: E402

SLICE, SEQ = et.SLICE, et.SEQ
NC = len(CLASSES)


def make_val_ds(syn_dir, postfix, chans, channel_aug, awgn=True, mapping='physical'):
    return TPrimeDataset_Transformer(
        protocols=CLASSES, ds_type='test', file_postfix=postfix, ds_path=syn_dir, snr_dbs=['30'], seq_len=SEQ,
        slice_len=SLICE, slice_overlap_ratio=et.OVERLAP_RATIO, raw_data_ratio=1.0, override_gen_map=False,
        apply_wchannel=None, transform=chan2sequence, channel_path=chans, use_channel_aug=channel_aug,
        use_sota=awgn, sota_type='awgn', use_cfo=False, max_cfo=2000, apply_noise=awgn, awgn_snr_range=(0.0, 30.0),
        chan_mapping=mapping)


def load_model(name, dev):
    ck = torch.load(os.path.join(EXP, 'checkpoints', name, 'modelNone_30_sm.pt'), map_location=dev)
    m = TransformerModel(classes=NC, d_model=2 * SLICE, seq_len=SEQ, nlayers=6, use_pos=True)
    m.load_state_dict(ck['model_state_dict'])
    return m.to(dev).eval(), {'best_val_loss_during_training': float(ck['loss']), 'best_epoch': ck.get('epoch')}


def summarize(y, p):
    cm = np.zeros((NC, NC), int)
    np.add.at(cm, (y, p), 1)
    present = cm.sum(1) > 0
    per = {c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(CLASSES) if present[i]}
    grp = {}
    for g in sorted(set(GROUP.values())):
        mk = np.isin(y, [i for i, c in enumerate(CLASSES) if GROUP[c] == g])
        if mk.any():
            grp[g] = float((y[mk] == p[mk]).mean())
    return {'n': int(len(y)), 'acc': float((y == p).mean()), 'balanced_acc': float(np.mean(list(per.values()))),
            'per_class': per, 'per_group': grp, 'confusion': cm.tolist()}


def real_metrics(y, p, sinr, run, bins):
    R = {'all': summarize(y, p)}
    for t in (0, 10):
        R[f'sinr_ge_{t}dB'] = summarize(y[sinr >= t], p[sinr >= t])
    R['by_sinr'] = {f'[{lo:g},{hi:g})': {'n': int(((sinr >= lo) & (sinr < hi)).sum()),
                                         'acc': float((y == p)[(sinr >= lo) & (sinr < hi)].mean())}
                    for lo, hi in bins if ((sinr >= lo) & (sinr < hi)).any()}
    R['by_run'] = {r: {'n': int((run == r).sum()), 'acc': float((y == p)[run == r].mean()),
                       'balanced_acc': float(np.mean([(p[(run == r) & (y == i)] == i).mean()
                                                      for i in np.unique(y[run == r])])),
                       'median_sinr_db': float(np.median(sinr[run == r]))} for r in np.unique(run)}
    return R


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['inh_baseline', 'inh_cmat', 'inh_cmat_foldX', 'inh_cmat_foldY',
                                                    'inh_cmat_fft'])
    ap.add_argument('--syn_dir', default=os.path.join(EXP, 'data/INH_SYNTH'))
    ap.add_argument('--val_tag', default='inh_baseline', help='run whose split pickle defines the validation split')
    ap.add_argument('--chans', default=os.path.join(CHANNELS, 'all'))
    ap.add_argument('--real_dir', default=os.path.join(EXP, 'data/INH_REAL'))
    ap.add_argument('--out', default=os.path.join(EXP, 'results'))
    ap.add_argument('--sinr_bins', nargs='+', type=float, default=[-100, -5, 0, 5, 10, 15, 20, 25, 30, 100])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bins = list(zip(a.sinr_bins[:-1], a.sinr_bins[1:]))

    val_sets = {'val_clean': make_val_ds(a.syn_dir, a.val_tag, a.chans, False, awgn=False),
                'val_awgn': make_val_ds(a.syn_dir, a.val_tag, a.chans, False),
                'val_cmat': make_val_ds(a.syn_dir, a.val_tag, a.chans, True)}
    ref = val_sets['val_clean']   # preprocessing for raw windows

    real = {}
    for pkg in ('A', 'B'):
        z = np.load(os.path.join(a.real_dir, f'{pkg}.npz'))
        X, nrep = real_obs(z['x'], ref)
        real[pkg] = dict(X=X, y=np.repeat(z['label'], nrep), sinr=np.repeat(z['sinr_db'], nrep),
                         run=np.repeat(z['run'], nrep), fs=np.repeat(z['fs'], nrep), taste=np.repeat(z['taste'], nrep))
        print(f'real {pkg}: {len(X)} observations', flush=True)

    results, preds = {}, {}
    for m in a.models:
        model, R = load_model(m, dev)
        save = {}
        for vn, ds in val_sets.items():
            y, p = eval_val(model, ds, dev)
            R[vn] = summarize(y, p)
            save[f'{vn}_y'], save[f'{vn}_p'] = y, p
            print(f'[{m}] {vn}: acc {R[vn]["acc"]:.4f}', flush=True)
        for pkg, d in real.items():
            p = predict(model, d['X'], dev)
            save[f'real_{pkg}_p'] = p
            R[f'real_{pkg}'] = real_metrics(d['y'], p, d['sinr'], d['run'], bins)
            print(f'[{m}] real {pkg}: acc {R[f"real_{pkg}"]["all"]["acc"]:.4f} | SINR>=10 dB '
                  f'{R[f"real_{pkg}"]["sinr_ge_10dB"]["acc"]:.4f} | balanced {R[f"real_{pkg}"]["all"]["balanced_acc"]:.4f}',
                  flush=True)
        preds[m] = save
        np.savez(os.path.join(a.out, f'preds_{m}.npz'), **save)
        results[m] = R

    # out-of-fold CMAT: each real window scored by the fold model that never saw its run's channels
    if {'inh_cmat_foldX', 'inh_cmat_foldY'} <= set(preds):
        R, save = {}, {}
        for pkg, d in real.items():
            seen_x = np.isin(d['run'], FOLDS['X'])          # runs whose channels the fold-X model trained on
            p = np.where(seen_x, preds['inh_cmat_foldY'][f'real_{pkg}_p'], preds['inh_cmat_foldX'][f'real_{pkg}_p'])
            save[f'real_{pkg}_p'] = p
            R[f'real_{pkg}'] = real_metrics(d['y'], p, d['sinr'], d['run'], bins)
            print(f'[inh_cmat_oof] real {pkg}: acc {R[f"real_{pkg}"]["all"]["acc"]:.4f} | SINR>=10 dB '
                  f'{R[f"real_{pkg}"]["sinr_ge_10dB"]["acc"]:.4f}', flush=True)
        np.savez(os.path.join(a.out, 'preds_inh_cmat_oof.npz'), **save)
        results['inh_cmat_oof'] = R

    np.savez(os.path.join(a.out, 'test_meta.npz'), classes=np.array(CLASSES),
             **{f'{pkg}_{k}': v for pkg, d in real.items() for k, v in d.items() if k != 'X'})
    json.dump(results, open(os.path.join(a.out, 'results.json'), 'w'), indent=1)
    print('wrote', os.path.join(a.out, 'results.json'))
