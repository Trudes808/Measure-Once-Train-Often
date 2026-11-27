"""Evaluate T-PRIME checkpoints on the POWDER 2026-10-23 test sets (one per link).

Models come from three experiments: inh_* (experiments/inh_cmat; inh_cmat carries the InH lab channels), ota_*
(experiments/powder_ota_cmat; the 2026-10-09 POWDER channels, other links) and p1023_* (here; the 2026-10-23 channels).
  val_clean / val_awgn / val_cmat_1023   synthetic validation split (InH split), and the same through the 10-23 channels
  real_<set>                             the OTA windows (make_real_set.py), by SINR, package, timing status and class
Accuracy counts every transformer observation (2 per window), as in the earlier evaluations. preds_<model>.npz keeps
the argmax (real_<set>_p) and the per-observation probabilities (real_<set>_prob, float16).
Results are merged into results/results.json, so a subset of models can be re-run with --models.
"""
import argparse, json, os, sys
import numpy as np
import torch
from p1023_common import EXP, INH_EXP, OTA_EXP, INH_SYNTH, CHANNELS, CLASSES, SETS

sys.path.insert(0, OTA_EXP)
from eval_ota import predict_proba  # noqa: E402  (also sets up the t-prime-ext imports)
from eval_inh import make_val_ds, summarize  # noqa: E402
from eval_tprime import real_obs, eval_val, SLICE, SEQ  # noqa: E402
from model_transformer import TransformerModel  # noqa: E402

MODELS = ['inh_baseline', 'inh_noaug', 'inh_phase', 'inh_cmat', 'ota_cmat', 'ota_cmat_moran', 'ota_cmat_ustar',
          'ota_lowsnr_baseline', 'ota_lowsnr_cmat', 'p1023_cmat', 'p1023_cmat_x310', 'p1023_cmat_b210',
          'p1023_cmat_both', 'p1023_cmat_rphase']
BINS = [-100, 0, 5, 10, 15, 20, 100]


def load_model(name, dev):
    root = {'inh': INH_EXP, 'ota': OTA_EXP, 'p1023': EXP}[name.split('_')[0]]
    ck = torch.load(os.path.join(root, 'checkpoints', name, 'modelNone_30_sm.pt'), map_location=dev)
    m = TransformerModel(classes=len(CLASSES), d_model=2 * SLICE, seq_len=SEQ, nlayers=6, use_pos=True)
    m.load_state_dict(ck['model_state_dict'])
    return m.to(dev).eval(), {'best_val_loss_during_training': float(ck['loss']), 'best_epoch': ck.get('epoch')}


def breakdown(y, p, sinr, key):
    return {q: {'n': int((key == q).sum()), 'acc': float((y == p)[key == q].mean()),
                'median_sinr_db': float(np.median(sinr[key == q]))} for q in np.unique(key)}


def real_metrics(y, p, sinr, package, timing, flagged):
    R = {'all': summarize(y, p)}
    for t in (0, 10):
        R[f'sinr_ge_{t}dB'] = summarize(y[sinr >= t], p[sinr >= t]) if (sinr >= t).any() else None
    R['by_sinr'] = {f'[{lo:g},{hi:g})': {'n': int(m.sum()), 'acc': float((y == p)[m].mean())}
                    for lo, hi in zip(BINS[:-1], BINS[1:]) for m in [(sinr >= lo) & (sinr < hi)] if m.any()}
    R['by_package'] = breakdown(y, p, sinr, package)
    R['by_timing'] = breakdown(y, p, sinr, timing)
    R['by_flagged'] = breakdown(y, p, sinr, flagged.astype(str))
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
                'val_awgn': make_val_ds(INH_SYNTH, 'inh_baseline', chans, False),
                'val_cmat_1023': make_val_ds(INH_SYNTH, 'inh_baseline', chans, True)}
    ref = val_sets['val_clean']
    real = {}
    for tag in SETS.values():
        z = np.load(os.path.join(a.real_dir, f'{tag}.npz'))
        X, nrep = real_obs(z['x'], ref)
        real[tag] = dict(X=X, **{k: np.repeat(z[k], nrep) for k in
                                 ('label', 'sinr_db', 'package', 'timing', 'flagged', 'taste', 'fs')})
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
            prob = predict_proba(model, d['X'], dev)
            p = prob.argmax(1)
            save[f'real_{tag}_p'], save[f'real_{tag}_prob'] = p, prob.astype(np.float16)
            R[f'real_{tag}'] = real_metrics(d['label'], p, d['sinr_db'], d['package'], d['timing'], d['flagged'])
            print(f'[{m}] real {tag}: acc {R[f"real_{tag}"]["all"]["acc"]:.4f} | SINR>=10 dB '
                  f'{R[f"real_{tag}"]["sinr_ge_10dB"]["acc"]:.4f}', flush=True)
        np.savez(os.path.join(a.out, f'preds_{m}.npz'), **save)
        results[m] = R
        json.dump({k: results[k] for k in MODELS if k in results}, open(path, 'w'), indent=1)

    np.savez(os.path.join(a.out, 'test_meta.npz'), classes=np.array(CLASSES),
             **{f'{tag}_{k}': v for tag, d in real.items() for k, v in d.items() if k != 'X'})
    print('wrote', path)
