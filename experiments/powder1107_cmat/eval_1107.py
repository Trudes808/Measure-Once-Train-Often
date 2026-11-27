"""Evaluate T-PRIME checkpoints on the POWDER 2026-11-07 TX-gain sweep (one test set per link, all gains).

Models come from four experiments: inh_* (experiments/inh_cmat), ota_* (experiments/powder_ota_cmat), p1023_*
(experiments/powder1023_cmat; the same links' 2026-10-23 channels) and p1107_* (here; this campaign's channels).
  val_clean / val_cmat_1107   synthetic validation split (InH split), clean and through the 2026-11-07 channels
  real_<set>                  the OTA windows (make_real_set.py), by TX gain, SINR and class
Accuracy counts every transformer observation (2 per window), as in the earlier evaluations. preds_<model>.npz keeps
the argmax per observation (real_<set>_p); test_meta.npz the labels, SINR and TX gain per observation.
Results are merged into results/results.json, so a subset of models can be re-run with --models.
"""
import argparse, json, os, sys
import numpy as np
import torch
from p1107_common import EXP, INH_EXP, P1023_EXP, INH_SYNTH, CHANNELS, CLASSES, SETS

OTA_EXP = os.path.join(EXP, os.pardir, 'powder_ota_cmat')
sys.path.insert(0, OTA_EXP)
from eval_ota import predict_proba  # noqa: E402  (also sets up the t-prime-ext imports)
from eval_inh import make_val_ds, summarize  # noqa: E402
from eval_tprime import real_obs, eval_val, SLICE, SEQ  # noqa: E402
from model_transformer import TransformerModel  # noqa: E402

MODELS = ['inh_noaug', 'inh_baseline', 'inh_phase', 'ota_lowsnr_cmat', 'p1023_cmat', 'p1107_cmat', 'p1107_cmat_snr5']
BINS = [-100, -15, -10, -5, 0, 5, 10, 15, 20, 100]


def load_model(name, dev):
    root = {'inh': INH_EXP, 'ota': OTA_EXP, 'p1023': P1023_EXP, 'p1107': EXP}[name.split('_')[0]]
    ck = torch.load(os.path.join(root, 'checkpoints', name, 'modelNone_30_sm.pt'), map_location=dev)
    m = TransformerModel(classes=len(CLASSES), d_model=2 * SLICE, seq_len=SEQ, nlayers=6, use_pos=True)
    m.load_state_dict(ck['model_state_dict'])
    return m.to(dev).eval(), {'best_val_loss_during_training': float(ck['loss']), 'best_epoch': ck.get('epoch')}


def real_metrics(y, p, sinr, gain):
    R = {'all': summarize(y, p)}
    for t in (0, 10):
        R[f'sinr_ge_{t}dB'] = summarize(y[sinr >= t], p[sinr >= t]) if (sinr >= t).any() else None
    R['by_gain'] = {str(g): dict(n=int((gain == g).sum()), acc=float((y == p)[gain == g].mean()),
                                 median_sinr_db=float(np.median(sinr[gain == g])),
                                 balanced_acc=summarize(y[gain == g], p[gain == g])['balanced_acc']) for g in np.unique(gain)}
    R['by_sinr'] = {f'[{lo:g},{hi:g})': {'n': int(m.sum()), 'acc': float((y == p)[m].mean())}
                    for lo, hi in zip(BINS[:-1], BINS[1:]) for m in [(sinr >= lo) & (sinr < hi)] if m.any()}
    return R


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=MODELS)
    ap.add_argument('--real_dir', default=os.path.join(EXP, 'data/REAL'))
    ap.add_argument('--out', default=os.path.join(EXP, 'results'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    chans = os.path.join(CHANNELS, 'all')
    val_sets = {'val_clean': make_val_ds(INH_SYNTH, 'inh_baseline', chans, False, awgn=False),
                'val_cmat_1107': make_val_ds(INH_SYNTH, 'inh_baseline', chans, True)}
    ref = val_sets['val_clean']
    real = {}
    for tag in SETS.values():
        z = np.load(os.path.join(a.real_dir, f'{tag}.npz'))
        X, nrep = real_obs(z['x'], ref)
        real[tag] = dict(X=X, **{k: np.repeat(z[k], nrep) for k in ('label', 'sinr_db', 'tx_gain', 'timing', 'taste', 'fs')})
        print(f'real {tag}: {len(X)} observations', flush=True)

    path = os.path.join(a.out, 'results.json')
    results = json.load(open(path)) if os.path.exists(path) else {}
    for m in a.models:
        model, R = load_model(m, dev)
        save = {}
        for vn, ds in val_sets.items():
            y, p = eval_val(model, ds, dev)
            R[vn] = summarize(y, p)
            print(f'[{m}] {vn}: acc {R[vn]["acc"]:.4f}', flush=True)
        for tag, d in real.items():
            p = predict_proba(model, d['X'], dev).argmax(1)
            save[f'real_{tag}_p'] = p
            R[f'real_{tag}'] = real_metrics(d['label'], p, d['sinr_db'], d['tx_gain'])
            print(f'[{m}] real {tag}: acc {R[f"real_{tag}"]["all"]["acc"]:.4f} | by gain '
                  + ' '.join(f'{g}:{v["acc"]:.3f}' for g, v in R[f'real_{tag}']['by_gain'].items()), flush=True)
        np.savez(os.path.join(a.out, f'preds_{m}.npz'), **save)
        results[m] = R
        json.dump({k: results[k] for k in MODELS if k in results}, open(path, 'w'), indent=1)

    np.savez(os.path.join(a.out, 'test_meta.npz'), classes=np.array(CLASSES),
             **{f'{tag}_{k}': v for tag, d in real.items() for k, v in d.items() if k != 'X'})
    print('wrote', path)
