"""Evaluate T-PRIME checkpoints on the POWDER OTA test sets (Moran- and USTAR-transmitted windows).

The InH models (inh_baseline, inh_noaug, inh_phase, inh_cmat) are site-independent apart from inh_cmat's InH
channels, and are evaluated as they are. The ota_* models were trained with the measured POWDER channels.
  val_clean / val_awgn / val_cmat_powder   synthetic validation split (InH split), and the same through POWDER channels
  real_moran / real_ustar                  the OTA windows (make_real_set.py), by SINR, link, class and, for USTAR,
                                           the dataset's presence flag (reference-supported vs schedule-inferred slot)
Accuracy counts every transformer observation (2 per window), as in the InH and HCRO evaluations.
The models end in LogSoftmax, so exp(output) is a probability per class. preds_<model>.npz keeps the argmax
(real_<tx>_p) and the per-observation probabilities (real_<tx>_prob, float16).
"""
import argparse, json, os, sys
import numpy as np
import torch
from ota_common import EXP, INH_EXP, INH_SYNTH, CHANNELS, CLASSES, TXS

sys.path.insert(0, INH_EXP)
from eval_inh import make_val_ds, summarize  # noqa: E402  (also sets up the t-prime-ext imports)
from eval_tprime import real_obs, eval_val, SLICE, SEQ  # noqa: E402
from model_transformer import TransformerModel  # noqa: E402

INH_MODELS = ('inh_baseline', 'inh_noaug', 'inh_phase', 'inh_cmat')


@torch.no_grad()
def predict_proba(model, X, dev, bs=1024):
    """Class probabilities (n, classes): the model outputs log-probabilities (LogSoftmax)."""
    return np.concatenate([model(torch.from_numpy(X[i:i + bs]).to(dev)).exp().cpu().numpy() for i in range(0, len(X), bs)])
BINS = [-100, -20, -15, -10, -5, 0, 5, 10, 100]


def load_model(name, dev):
    root = os.path.join(INH_EXP if name in INH_MODELS else EXP, 'checkpoints', name)
    ck = torch.load(os.path.join(root, 'modelNone_30_sm.pt'), map_location=dev)
    m = TransformerModel(classes=len(CLASSES), d_model=2 * SLICE, seq_len=SEQ, nlayers=6, use_pos=True)
    m.load_state_dict(ck['model_state_dict'])
    return m.to(dev).eval(), {'best_val_loss_during_training': float(ck['loss']), 'best_epoch': ck.get('epoch')}


def real_metrics(y, p, sinr, link, presence):
    R = {'all': summarize(y, p)}
    for t in (-5, 0):
        R[f'sinr_ge_{t}dB'] = summarize(y[sinr >= t], p[sinr >= t]) if (sinr >= t).any() else None
    R['by_sinr'] = {f'[{lo:g},{hi:g})': {'n': int(m.sum()), 'acc': float((y == p)[m].mean())}
                    for lo, hi in zip(BINS[:-1], BINS[1:]) for m in [(sinr >= lo) & (sinr < hi)] if m.any()}
    R['by_link'] = {l: {'n': int((link == l).sum()), 'acc': float((y == p)[link == l].mean()),
                        'acc_sinr_ge_0dB': float((y == p)[(link == l) & (sinr >= 0)].mean()) if ((link == l) & (sinr >= 0)).any() else None,
                        'median_sinr_db': float(np.median(sinr[link == l]))} for l in np.unique(link)}
    R['by_presence'] = {q: {'n': int((presence == q).sum()), 'acc': float((y == p)[presence == q].mean()),
                            'median_sinr_db': float(np.median(sinr[presence == q]))} for q in np.unique(presence)}
    return R


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=list(INH_MODELS) + ['ota_cmat', 'ota_cmat_moran', 'ota_cmat_ustar',
                                                                     'ota_lowsnr_baseline', 'ota_lowsnr_cmat'])
    ap.add_argument('--real_dir', default=os.path.join(EXP, 'data/OTA_REAL'))
    ap.add_argument('--out', default=os.path.join(EXP, 'results'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    chans = os.path.join(CHANNELS, 'all')
    val_sets = {'val_clean': make_val_ds(INH_SYNTH, 'inh_baseline', chans, False, awgn=False),
                'val_awgn': make_val_ds(INH_SYNTH, 'inh_baseline', chans, False),
                'val_cmat_powder': make_val_ds(INH_SYNTH, 'inh_baseline', chans, True)}
    ref = val_sets['val_clean']
    real = {}
    for tx in TXS:
        z = np.load(os.path.join(a.real_dir, f'{tx}.npz'))
        X, nrep = real_obs(z['x'], ref)
        real[tx] = dict(X=X, **{k: np.repeat(z[k], nrep) for k in
                                ('label', 'sinr_db', 'link', 'presence', 'taste', 'fs', 'package')})
        print(f'real {tx}: {len(X)} observations', flush=True)

    results = {}
    for m in a.models:
        model, R = load_model(m, dev)
        save = {}
        for vn, ds in val_sets.items():
            y, p = eval_val(model, ds, dev)
            R[vn] = summarize(y, p)
            print(f'[{m}] {vn}: acc {R[vn]["acc"]:.4f}', flush=True)
        for tx, d in real.items():
            prob = predict_proba(model, d['X'], dev)
            p = prob.argmax(1)
            save[f'real_{tx}_p'], save[f'real_{tx}_prob'] = p, prob.astype(np.float16)
            R[f'real_{tx}'] = real_metrics(d['label'], p, d['sinr_db'], d['link'], d['presence'])
            g0 = R[f'real_{tx}']['sinr_ge_0dB']
            print(f'[{m}] real {tx}: acc {R[f"real_{tx}"]["all"]["acc"]:.4f} | SINR>=0 dB '
                  f'{g0["acc"] if g0 else float("nan"):.4f}', flush=True)
        np.savez(os.path.join(a.out, f'preds_{m}.npz'), **save)
        results[m] = R

    np.savez(os.path.join(a.out, 'test_meta.npz'), classes=np.array(CLASSES),
             **{f'{tx}_{k}': v for tx, d in real.items() for k, v in d.items() if k != 'X'})
    json.dump(results, open(os.path.join(a.out, 'results.json'), 'w'), indent=1)
    print('wrote', os.path.join(a.out, 'results.json'))
