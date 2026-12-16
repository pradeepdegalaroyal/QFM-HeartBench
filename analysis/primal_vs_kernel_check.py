"""Primal against kernel form of the QSVM, on real CVD records.

Run with:  python analysis/primal_vs_kernel_check.py

Reads (read-only):
  the CVD cohort through qfmb.data.load_cvd
Writes:
  results/tables/primal_vs_kernel.csv

Why this exists
  For n qubits the fidelity kernel is a linear kernel on the real vector phi(x) of
  kernels.explicit_features, because phi(x) . phi(x') = |<psi(x)|psi(x')>|^2 holds as an
  identity. QSVM therefore solves the same problem in either form, and switches to the
  primal form above primal_threshold training records so that the CVD folds stay feasible.
  The two forms are the same problem but not the same arithmetic, so this script measures
  how far apart they land on real records at the bandwidths the CVD runs select.

What it measures, per feature map and per (bandwidth, C)
  n_train, n_test  the size of the two blocks, repeated on every row
  n_iter, converged  liblinear iterations used and whether it stopped before max_iter
  resid      max |phi phi^T - K| on the training block, the identity residual. phi is
             float32 by default, so this is a float32 rounding figure, not a modelling error.
  agree      fraction of test records on which the two forms predict the same label
  corr       Pearson correlation of the two decision functions over the test records
  ba_kernel, ba_primal, d_ba   balanced accuracy of each form and the primal minus kernel gap

Both forms get identical data, identical bandwidth, identical C and identical class
weighting, so any gap is arithmetic alone.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC, LinearSVC

from qfmb.data import load_cvd
from qfmb.kernels import explicit_features, fidelity_kernel
from qfmb.models.quantum import QSVM
from qfmb.preprocessing import make_preprocessor

# The CVD grid search selects these bandwidths, so they are the ones that matter.
BANDWIDTHS = [0.05, 0.10, 0.25]
CS = [1.0, 10.0]
# the internal names of circuits.FEATURE_MAPS; "VQE" is the ZZ (VQE) map of the paper
MAPS = ["RX", "Pauli-Z", "Hadamard", "Strongly Entangling", "VQE", "Angle Encoding"]
N_RECORDS = 3000
N_TRAIN = 2000  # the CVD subsample size that the sensitivity experiments also use
N_QUBITS = 6
SEED = 0
OUT = os.path.join(ROOT, "results", "tables", "primal_vs_kernel.csv")


def main() -> int:
    ds = load_cvd(n=N_RECORDS, seed=SEED)
    y = np.asarray(ds.y).astype(int)
    idx_tr, idx_te = train_test_split(
        np.arange(len(y)), train_size=N_TRAIN, stratify=y, random_state=SEED)
    # The pipeline's own preprocessor: impute, one-hot, standardize, whitened PCA.
    pre = make_preprocessor(ds.numeric, ds.categorical, "pca", N_QUBITS, seed=SEED)
    Xtr = pre.fit_transform(ds.X.iloc[idx_tr])
    Xte = pre.transform(ds.X.iloc[idx_te])
    ytr, yte = y[idx_tr], y[idx_te]
    print(f"CVD records {len(y)}, train {len(ytr)}, test {len(yte)}, "
          f"positive rate {y.mean():.3f}", flush=True)

    rows = []
    for fmap in MAPS:
        for lam in BANDWIDTHS:
            probe = QSVM(feature_map=fmap, bandwidth=lam, seed=SEED)
            psi_tr, psi_te = probe._states(Xtr), probe._states(Xte)
            K_tr = fidelity_kernel(psi_tr)
            K_te = fidelity_kernel(psi_te, psi_tr)
            phi_tr, phi_te = explicit_features(psi_tr), explicit_features(psi_te)
            resid = float(np.abs(phi_tr @ phi_tr.T - K_tr).max())
            for C in CS:
                ker = SVC(kernel="precomputed", C=C, class_weight="balanced",
                          probability=False, random_state=SEED).fit(K_tr, ytr)
                pri = LinearSVC(C=C, loss="hinge", class_weight="balanced", dual=True,
                                intercept_scaling=10.0, max_iter=50000, tol=1e-4,
                                random_state=SEED).fit(phi_tr, ytr)
                f_ker = ker.decision_function(K_te)
                f_pri = pri.decision_function(phi_te)
                p_ker = (f_ker > 0).astype(int)
                p_pri = (f_pri > 0).astype(int)
                rows.append(dict(
                    feature_map=fmap, bandwidth=lam, C=C,
                    n_train=len(ytr), n_test=len(yte), resid=resid,
                    n_iter=int(np.max(pri.n_iter_)), converged=bool(
                        np.max(pri.n_iter_) < 50000),
                    agree=float((p_ker == p_pri).mean()),
                    corr=float(np.corrcoef(f_ker, f_pri)[0, 1]),
                    ba_kernel=float(balanced_accuracy_score(yte, p_ker)),
                    ba_primal=float(balanced_accuracy_score(yte, p_pri)),
                    d_ba=float(balanced_accuracy_score(yte, p_pri)
                               - balanced_accuracy_score(yte, p_ker))))
                print(f"  {fmap:22s} lam={lam:<5} C={C:<5} resid={resid:.2e} "
                      f"agree={rows[-1]['agree']:.4f} corr={rows[-1]['corr']:.4f} "
                      f"d_ba={rows[-1]['d_ba']:+.4f} n_iter={rows[-1]['n_iter']}",
                      flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nwrote {OUT}  ({len(df)} rows)")
    print(f"agreement   min {df.agree.min():.4f}  mean {df.agree.mean():.4f}")
    print(f"correlation min {df['corr'].min():.4f}")
    print(f"identity residual max {df.resid.max():.2e}")
    print(f"max |d_ba| {df.d_ba.abs().max():.4f} "
          f"({100 * df.d_ba.abs().max():.2f} pp)")
    print(f"primal solver converged in {int(df.converged.sum())} of {len(df)} settings, "
          f"max liblinear iterations {int(df.n_iter.max())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
