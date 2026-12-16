"""Re-run the noise-suite folds with exact (noiseless, infinite-shot) probabilities.

Usage: python analysis/noise_exact_refit.py <runs_results_dir> <results_dir>
  e.g. python analysis/noise_exact_refit.py runs/results results

Why this exists. In the noise suite every kernel entry is estimated from 2,048 shots and the
training Gram matrix is then projected back onto the positive semi-definite cone, whereas the
VQC only samples its class probability. That asymmetry, not the circuits, is what moves the
families relative to one another. This script removes it: it rebuilds exactly the same folds
and the same selected hyper-parameters, then evaluates every model with exact probabilities.

The fold reconstruction is checked rather than assumed. The kernel-target alignment that this
script recomputes must match the value stored in the run record, and the training-set size
must match too, otherwise the script stops.

This step needs the raw run records of the noise suite, so it runs on the machine that holds
them. Its output, results/tables/noise_exact_refit.csv, is shipped with the repository, so the
numbers quoted in the paper regenerate from that file without a cluster.
"""
import sys, json, glob, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from qfmb import data as data_mod
from qfmb.preprocessing import make_preprocessor
from qfmb.circuits import feature_map
from qfmb.simulator import statevectors
from qfmb.kernels import fidelity_kernel, kernel_target_alignment
from qfmb.metrics import classification_metrics
from qfmb.models.quantum import VQC
from qfmb.noise import _kernel_models
from qfmb.circuits import FEATURE_MAPS

RUNS = os.path.join(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "runs", "results"), "noise")
OUT_DIR = os.path.join(sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "results"), "tables")
MAX_TRAIN = 300
def stored(ds, fam, fmap, level, f):
    tag = {"kernel": "QSVM-QGPC", "vqc": "VQC"}[fam]
    safe = re.sub(r"[^A-Za-z0-9_.=-]+", "-", f"{tag}-{fmap}")
    p = f"{RUNS}/noise__{ds}__{safe}__{level}__f{f}.json"
    return json.load(open(p))

rows = []
for ds in ("chd", "hdc_ext"):
    D = data_mod.load(ds)
    skf = StratifiedKFold(5, shuffle=True, random_state=1000)
    splits = list(skf.split(D.X, D.y))
    for f in range(5):
        tr, te = splits[f]
        if len(tr) > MAX_TRAIN:   # identical rule to noise.run_noise_task
            rng = np.random.default_rng(7000 + f)
            keep = np.concatenate([rng.choice(np.flatnonzero(D.y[tr] == c),
                                              int(round(MAX_TRAIN * np.mean(D.y[tr] == c))), replace=False)
                                   for c in (0, 1)])
            tr = np.sort(tr[keep])
        seed = 7000 + f
        pre = make_preprocessor(D.numeric, D.categorical, "pca", 6, seed)
        Ztr = pre.fit_transform(D.X.iloc[tr]); Zte = pre.transform(D.X.iloc[te])
        ytr, yte = D.y[tr], D.y[te]
        n = Ztr.shape[1]
        for fmap in FEATURE_MAPS:
            # kernel family: hyper-parameters from the stored QSVM record
            rk = stored(ds, "kernel", fmap, "shots", f)
            hpk = rk["models"]["qsvm"]["hyperparameters"]
            lam, C = hpk["bandwidth"], hpk["C"]
            assert rk["models"]["qsvm"]["n_train"] == len(tr), (ds, fmap, f)
            psi_tr = statevectors(feature_map(fmap, n, 2), n, lam * Ztr)
            psi_te = statevectors(feature_map(fmap, n, 2), n, lam * Zte)
            K = fidelity_kernel(psi_tr); Kt = fidelity_kernel(psi_te, psi_tr)
            kta = kernel_target_alignment(K, ytr)
            stored_kta = rk["models"]["qsvm"]["kta_exact"]
            assert abs(kta - stored_kta) < 1e-9, (ds, fmap, f, kta, stored_kta)
            res = _kernel_models(K, Kt, ytr, C, seed)
            for name in ("qsvm", "qgpc"):
                yp, _, _ = res[name]
                ba = classification_metrics(yte, yp)["balanced_accuracy"]
                rows.append(dict(ds=ds, map=fmap, fold=f, model=name, ba_exact=ba, kta_exact_recalc=kta,
                                 kta_exact_stored=stored_kta, n_train=len(tr)))
            # VQC family: bandwidth from stored VQC record, noiseless training and inference
            rv = stored(ds, "vqc", fmap, "shots", f)
            lamv = rv["models"]["vqc"]["hyperparameters"]["bandwidth"]
            v = VQC(feature_map=fmap, n_layers=2, bandwidth=lamv, optimizer="spsa", maxiter=200,
                    class_weight=None, shots=None, init="qiskit", seed=seed).fit(Ztr, ytr)
            p = v.predict_proba(Zte)[:, 1]
            ba = classification_metrics(yte, (p >= 0.5).astype(int), p, p)["balanced_accuracy"]
            rows.append(dict(ds=ds, map=fmap, fold=f, model="vqc", ba_exact=ba, kta_exact_recalc=np.nan,
                             kta_exact_stored=np.nan, n_train=len(tr), bw_vqc=lamv))
            print(ds, fmap, f, "done", flush=True)
out = os.path.join(OUT_DIR, "noise_exact_refit.csv")
pd.DataFrame(rows).sort_values(["ds", "map", "fold", "model"]).to_csv(out, index=False)
print("wrote", out)
