"""Evaluate the 33-class T-PRIME models (32 waveforms + noise) on every InH and POWDER test set.

Each test set is the 32-class experiment's signal windows, unchanged and in the same order, followed by that set's
noise windows (make_noise_sets.py). So the first n_signal observations of a set line up one-to-one with the saved
predictions of the 32-class models. Noise windows carry label 32 and SINR NaN.

Labels are per observation. A window gives two 544-sample observations, and in a low-duty waveform one of them can lie
in a pulse gap. An observation of a signal window in which the aligned source is zero throughout (active_fraction.py)
is labelled noise, as in training (train.sh, --silent_label noise). It keeps its window's SINR in the metadata, but it
counts as noise in every metric: 'signal' below means an observation with the transmitter on.
  val_clean / val_awgn        synthetic validation split of data/SYNTH33 (noise class included), clean and AWGN 0-30 dB
  val_cmat_<env>              the same through an environment's measured channels (noise never goes through a channel)
  <env>_<set>                 over-the-air windows: signal accuracy (all and SINR >= 0 dB), noise recall (all noise
                              observations, the noise windows, the transmitter-silent observations), the share of
                              signal observations called noise, and the 33 x 33 confusion matrix at SINR >= 0 dB plus noise
Every model is run on every set, so each environment's own CMAT model (CMAT_OF) can be compared with the others.
Accuracy counts every transformer observation (2 per window), as in the earlier evaluations.
Outputs in results/:
  preds_<model>.npz    <env>_<set>_p (argmax per observation) and <env>_<set>_pn (probability of the noise class, float16)
  test_meta.npz        per observation: label (noise for a transmitter-silent observation), label_window (its window's
                       class), silent, sinr_db, fs, capture, run, link, tx_gain, is_noise (cut from a noise window),
                       host_class; n_signal (observations of signal windows, silent ones included)
  preds32_<model>.npz  the 32-class counterparts on the noise windows only: <env>_<set>_noise_p (what a model without
                       a noise class calls noise)
  results.json         the metrics above per model and set
"""
import argparse, json, os, sys
import numpy as np
import torch
from nz_common import EXP, ROOT, TPRIME, SYNTH, REAL, SETS, CHANNELS, CLASSES, CLASSES32, NOISE

sys.path.insert(0, os.path.join(TPRIME, 'cmat_hcro'))
import eval_tprime as et  # noqa: E402  (puts t-prime-ext and TPrime_transformer on sys.path)
from eval_tprime import real_obs, eval_val, chan2sequence  # noqa: E402
from preprocessing.TPrime_dataset import TPrimeDataset_Transformer  # noqa: E402
from model_transformer import TransformerModel  # noqa: E402

SLICE, SEQ = et.SLICE, et.SEQ
NC, NZ = len(CLASSES), CLASSES.index(NOISE)
MODELS = ['nz_inh_noaug', 'nz_inh_baseline', 'nz_inh_cmat', 'nz_ota_cmat', 'nz_p1023_cmat', 'nz_p1107_cmat']
CMAT_OF = {'inh': 'nz_inh_cmat', 'p1016': 'nz_ota_cmat', 'p1023': 'nz_p1023_cmat', 'p1107': 'nz_p1107_cmat'}
# the 32-class counterparts and the experiment that holds each checkpoint
LEGACY = {'inh_noaug': 'inh_cmat', 'inh_baseline': 'inh_cmat', 'inh_cmat': 'inh_cmat', 'ota_cmat': 'powder_ota_cmat',
          'p1023_cmat': 'powder1023_cmat', 'p1107_cmat': 'powder1107_cmat'}
VAL_TAG = 'nz_inh_baseline'   # run whose split pickle defines the validation split (all runs share the seed)


def make_val_ds(chans, channel_aug, awgn=True):
    return TPrimeDataset_Transformer(
        protocols=CLASSES, ds_type='test', file_postfix=VAL_TAG, ds_path=SYNTH, snr_dbs=['30'], seq_len=SEQ,
        slice_len=SLICE, slice_overlap_ratio=et.OVERLAP_RATIO, raw_data_ratio=1.0, override_gen_map=False,
        apply_wchannel=None, transform=chan2sequence, channel_path=chans, use_channel_aug=channel_aug,
        use_sota=awgn, sota_type='awgn', use_cfo=False, max_cfo=2000, apply_noise=awgn, awgn_snr_range=(0.0, 30.0),
        chan_mapping='physical', chan_aug_skip=(NOISE,), silent_label=NOISE)   # labels come from the training run's split


def load_model(path, nc, dev):
    ck = torch.load(os.path.join(path, 'modelNone_30_sm.pt'), map_location=dev)
    m = TransformerModel(classes=nc, d_model=2 * SLICE, seq_len=SEQ, nlayers=6, use_pos=True)
    m.load_state_dict(ck['model_state_dict'])
    return m.to(dev).eval(), {'best_val_loss_during_training': float(ck['loss']), 'best_epoch': ck.get('epoch')}


@torch.no_grad()
def predict_proba(model, X, dev, bs=2048):
    return np.concatenate([model(torch.from_numpy(X[i:i + bs]).to(dev)).exp().cpu().numpy() for i in range(0, len(X), bs)])


def summarize(y, p):
    cm = np.zeros((NC, NC), int)
    np.add.at(cm, (y, p), 1)
    per = {c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(CLASSES) if cm[i].sum() > 0}
    return {'n': int(len(y)), 'acc': float((y == p).mean()), 'balanced_acc': float(np.mean(list(per.values()))),
            'per_class': per, 'confusion': cm.tolist()}


def load_set(env, st):
    """Signal windows of the 32-class test set, then the noise windows; metadata per window."""
    z, nz = np.load(SETS[(env, st)]), np.load(os.path.join(REAL, f'noise_{env}_{st}.npz'))
    ns, nn = len(z['x']), len(nz['x'])
    blank = np.full(ns, '', dtype='<U8')
    if env == 'inh':
        cap, run, link = np.char.add(np.char.add('run', z['run'].astype(str)), f'_{st}'), z['run'].astype(str), blank
        nrun, nlink = np.array([c[3:].rsplit('_', 1)[0] for c in nz['capture']]), np.full(nn, '', dtype='<U8')
    elif env == 'p1016':
        link = z['link'].astype(str)
        cap = np.char.add(np.char.add(z['run'].astype(str), '_'), np.array([l.split('->')[1] for l in link]))
        run = z['run'].astype(str)
        nrun = np.array([c.rsplit('_', 1)[0] for c in nz['capture']])
        nlink = np.array([f'{st}->' + c.rsplit('_', 1)[1] for c in nz['capture']])
    else:
        cap = run = z['run'].astype(str)
        link, nrun, nlink = blank, nz['capture'].astype(str), np.full(nn, '', dtype='<U8')
    gain = z['tx_gain'] if 'tx_gain' in z.files else np.full(ns, -1)
    meta = dict(label=np.concatenate([z['label'], nz['label']]), sinr_db=np.concatenate([z['sinr_db'], nz['sinr_db']]),
                fs=np.concatenate([z['fs'], nz['fs']]), capture=np.concatenate([cap, nz['capture'].astype(str)]),
                run=np.concatenate([run, nrun]), link=np.concatenate([link, nlink]),
                tx_gain=np.concatenate([gain, nz['tx_gain']]).astype(int),
                is_noise=np.concatenate([np.zeros(ns, bool), np.ones(nn, bool)]),
                host_class=np.concatenate([np.full(ns, '', dtype='<U32'), nz['host_class'].astype(str)]))
    return np.concatenate([z['x'], nz['x']]), meta, ns


def real_metrics(y, p, sinr, cut, silent):
    """cut: observations of the noise windows; silent: transmitter-silent observations of signal windows. Both are noise."""
    noise = cut | silent
    assert np.array_equal(noise, y == NZ)
    sig, ge0 = ~noise, np.nan_to_num(sinr, nan=-999.0) >= 0
    share = lambda m: float((p[m] == NZ).mean()) if m.any() else None
    R = {'n_signal': int(sig.sum()), 'n_noise': int(noise.sum()), 'n_noise_windows': int(cut.sum()),
         'n_silent': int(silent.sum()),
         'acc_signal': float((y == p)[sig].mean()), 'acc_signal_sinr_ge_0dB': float((y == p)[sig & ge0].mean()),
         'n_signal_sinr_ge_0dB': int((sig & ge0).sum()),
         'noise_recall': share(noise), 'noise_recall_noise_windows': share(cut), 'noise_recall_silent': share(silent),
         'signal_called_noise': float((p[sig] == NZ).mean()),
         'signal_called_noise_sinr_ge_0dB': float((p[sig & ge0] == NZ).mean()),
         'signal_called_noise_sinr_lt_0dB': float((p[sig & ~ge0] == NZ).mean()) if (sig & ~ge0).any() else None}
    m = (sig & ge0) | noise
    R['sinr_ge_0dB_plus_noise'] = summarize(y[m], p[m])
    return R


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=MODELS)
    ap.add_argument('--out', default=os.path.join(EXP, 'results'))
    ap.add_argument('--skip_val', action='store_true')
    ap.add_argument('--skip_legacy', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    AF = np.load(os.path.join(EXP, 'results', 'active_fraction.npz'))   # active_fraction.py: model-independent
    val_sets = {'val_clean': make_val_ds(CHANNELS['inh'] + '/all', False, awgn=False),
                'val_awgn': make_val_ds(CHANNELS['inh'] + '/all', False),
                **{f'val_cmat_{e}': make_val_ds(c + '/all', True) for e, c in CHANNELS.items()}}
    ref = val_sets['val_clean']
    # self-check: the real-window path equals the dataset path when nothing is augmented
    x_ds, _ = ref[0]
    info = ref.ds_info['ds_indexes']['test']['data'][ref.ds_info['ixs_maps']['test'][0]]
    import scipy.io as sio
    xr, _ = real_obs(sio.loadmat(info['path'])['waveform'][:, 0][None], ref)
    assert np.allclose(xr[ref.generate_windows(1024).index(info['sample_ix'])], x_ds, atol=1e-5)
    print('preprocessing self-check passed', flush=True)
    lab = np.array(list(ref.ds_info['ds_indexes']['test']['labels'].values()))
    src = np.array([v['src_label'] for v in ref.ds_info['ds_indexes']['test']['data'].values()])
    print(f'validation split: {len(lab)} observations, {int(((lab == NZ) & (src != NZ)).sum())} transmitter-silent ones '
          f'labelled noise, {int((src == NZ).sum())} from the noise class', flush=True)

    models = {m: load_model(os.path.join(EXP, 'checkpoints', m), NC, dev) for m in a.models}
    legacy = {} if a.skip_legacy else {m: load_model(os.path.join(ROOT, e, 'checkpoints', m), 32, dev)[0]
                                       for m, e in LEGACY.items()}
    path = os.path.join(a.out, 'results.json')
    results = json.load(open(path)) if os.path.exists(path) else {}
    for m, (_, info) in models.items():
        results[m] = dict(info)

    if not a.skip_val:
        for m, (model, _) in models.items():
            own = [e for e, k in CMAT_OF.items() if k == m]
            for vn, ds in val_sets.items():
                if vn.startswith('val_cmat_') and own and vn[9:] not in own:
                    continue     # a CMAT model is validated through its own library; the baselines through all four
                y, p = eval_val(model, ds, dev)
                results[m][vn] = summarize(y, p)
                print(f'[{m}] {vn}: acc {results[m][vn]["acc"]:.4f}', flush=True)

    preds, preds32, meta_all = {m: {} for m in models}, {m: {} for m in legacy}, {}
    for env, st in SETS:
        key = f'{env}_{st}'
        x, meta, ns = load_set(env, st)
        X, nrep = real_obs(x, ref)
        meta = {k: np.repeat(v, nrep) for k, v in meta.items()}
        # per-observation labels: an observation of a signal window with the transmitter silent throughout is noise
        active = AF[f'{key}_active']
        assert len(active) == ns * nrep and nrep == 2
        noise = meta['is_noise']
        silent = np.concatenate([active == 0, np.zeros(len(noise) - ns * nrep, bool)])
        meta['label_window'], meta['silent'] = meta['label'], silent
        meta['label'] = np.where(silent, NZ, meta['label'])
        y, sinr = meta['label'], meta['sinr_db']
        meta_all.update({f'{key}_{k}': v for k, v in meta.items()})
        meta_all[f'{key}_n_signal'] = ns * nrep
        print(f'{key}: {ns * nrep - int(silent.sum())} signal observations, {int(silent.sum())} transmitter-silent ones and '
              f'{int(noise.sum())} from noise windows', flush=True)
        for m, (model, _) in models.items():
            prob = predict_proba(model, X, dev)
            p = prob.argmax(1)
            preds[m][f'{key}_p'], preds[m][f'{key}_pn'] = p, prob[:, NZ].astype(np.float16)
            R = results[m][key] = real_metrics(y, p, sinr, noise, silent)
            print(f'  [{m}] signal {R["acc_signal"]:.4f} | SINR>=0 dB {R["acc_signal_sinr_ge_0dB"]:.4f} | noise recall '
                  f'{R["noise_recall"]:.4f} (noise windows {R["noise_recall_noise_windows"]:.4f}, silent '
                  f'{R["noise_recall_silent"]:.4f}) | signal called noise at SINR>=0 dB '
                  f'{R["signal_called_noise_sinr_ge_0dB"]:.4f}', flush=True)
        for m, model in legacy.items():
            p = predict_proba(model, X[noise], dev).argmax(1)
            preds32[m][f'{key}_noise_p'] = p
            top = np.bincount(p, minlength=32)
            print(f'  [32-class {m}] calls noise: ' + ', '.join(f'{CLASSES32[i]} {top[i] / len(p):.0%}'
                                                               for i in np.argsort(-top)[:3]), flush=True)
        del X

    for m in models:
        np.savez(os.path.join(a.out, f'preds_{m}.npz'), **preds[m])
    for m in legacy:
        np.savez(os.path.join(a.out, f'preds32_{m}.npz'), **preds32[m])
    np.savez_compressed(os.path.join(a.out, 'test_meta.npz'), classes=np.array(CLASSES), **meta_all)
    json.dump(results, open(path, 'w'), indent=1)
    print('wrote', path)
