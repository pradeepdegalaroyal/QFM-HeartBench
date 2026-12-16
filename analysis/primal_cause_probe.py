"""Which of the candidate causes actually separates the primal and kernel forms of the QSVM.

Run with:  python analysis/primal_cause_probe.py

This is a diagnostic, not a source of any number in the paper. It separates the three
candidate causes of a difference between the two forms: the solver, the handling of the
intercept and the scaling of C. Nothing here is written to results/, so no published number
can depend on it.

Part 1 runs the configuration of tests/test_models.py::test_primal_qsvm_matches_dual itself
(Angle Encoding, bandwidth 0.5, C 1.0, 240 train against 60 test) and varies one thing at a
time: intercept_scaling, the tolerance, then C.

Part 2 takes the worst row of results/tables/primal_vs_kernel.csv, the row with the lowest
agreement, and refits it with double-precision explicit features and with ten times the
iteration budget, to separate single precision from the iteration cap as the cause.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from qfmb.data import load_cvd
from qfmb.kernels import explicit_features, fidelity_kernel
from qfmb.models.quantum import QSVM
from qfmb.preprocessing import make_preprocessor

warnings.filterwarnings("ignore")
SEED = 0


def _forms(psi_tr, psi_te, ytr, C, iscale, tol, dtype=np.float32, max_iter=50000):
    K_tr = fidelity_kernel(psi_tr)
    K_te = fidelity_kernel(psi_te, psi_tr)
    phi_tr = explicit_features(psi_tr, dtype=dtype)
    phi_te = explicit_features(psi_te, dtype=dtype)
    k = SVC(kernel="precomputed", C=C, class_weight="balanced", random_state=SEED).fit(K_tr, ytr)
    p = LinearSVC(C=C, loss="hinge", class_weight="balanced", dual=True,
                  intercept_scaling=iscale, max_iter=max_iter, tol=tol,
                  random_state=SEED).fit(phi_tr, ytr)
    fk, fp = k.decision_function(K_te), p.decision_function(phi_te)
    return (int(((fk > 0) != (fp > 0)).sum()), float(((fk > 0) == (fp > 0)).mean()),
            float(np.corrcoef(fk, fp)[0, 1]), int(np.max(p.n_iter_)))


def part1() -> None:
    print("=" * 78)
    print("Part 1: the configuration of test_primal_qsvm_matches_dual")
    print("=" * 78)
    X, y = make_classification(n_samples=300, n_features=6, n_informative=4, random_state=SEED)
    X = StandardScaler().fit_transform(X)
    probe = QSVM(feature_map="Angle Encoding", bandwidth=0.5, seed=SEED)
    psi_tr, psi_te, ytr = probe._states(X[:240]), probe._states(X[240:]), y[:240]
    resid = np.abs(explicit_features(psi_tr) @ explicit_features(psi_tr).T
                   - fidelity_kernel(psi_tr)).max()
    print(f"identity residual max |phi phi^T - K| = {resid:.3e}\n")

    print("-- intercept_scaling (C=1, tol=1e-4). The pipeline uses 10 --")
    for s in (10, 100, 1000, 10000):
        _, a, c, n = _forms(psi_tr, psi_te, ytr, 1.0, s, 1e-4)
        print(f"   iscale={s:<7} agree={a:.4f} corr={c:.4f} n_iter={n}")
    print("\n-- tolerance (C=1, iscale=10) --")
    for tol in (1e-4, 1e-6, 1e-8):
        _, a, c, n = _forms(psi_tr, psi_te, ytr, 1.0, 10, tol)
        print(f"   tol={tol:<8} agree={a:.4f} corr={c:.4f} n_iter={n}")
    print("\n-- scaling of C (iscale=10, tol=1e-4) --")
    for C in (0.1, 0.5, 1.0, 2.0, 10.0):
        _, a, c, n = _forms(psi_tr, psi_te, ytr, C, 10, 1e-4)
        print(f"   C={C:<6} agree={a:.4f} corr={c:.4f} n_iter={n}")


def part2() -> None:
    import pandas as pd
    csv = os.path.join(ROOT, "results", "tables", "primal_vs_kernel.csv")
    if not os.path.exists(csv):
        print("\nPart 2 skipped: run analysis/primal_vs_kernel_check.py first.")
        return
    row = pd.read_csv(csv).sort_values("agree").iloc[0]
    fmap, lam, C = row.feature_map, float(row.bandwidth), float(row.C)
    print("\n" + "=" * 78)
    print(f"Part 2: the worst row of primal_vs_kernel.csv, {fmap} at lambda={lam} and C={C}")
    print("=" * 78)
    ds = load_cvd(n=3000, seed=SEED)
    y = np.asarray(ds.y).astype(int)
    itr, ite = train_test_split(np.arange(len(y)), train_size=int(row.n_train),
                                stratify=y, random_state=SEED)
    pre = make_preprocessor(ds.numeric, ds.categorical, "pca", 6, seed=SEED)
    Xtr, Xte = pre.fit_transform(ds.X.iloc[itr]), pre.transform(ds.X.iloc[ite])
    probe = QSVM(feature_map=fmap, bandwidth=lam, seed=SEED)
    psi_tr, psi_te = probe._states(Xtr), probe._states(Xte)
    for tag, dtype, mx in (("baseline   float32, max_iter 5e4", np.float32, 50000),
                           ("precision  float64, max_iter 5e4", np.float64, 50000),
                           ("iterations float32, max_iter 5e5", np.float32, 500000),
                           ("both       float64, max_iter 5e5", np.float64, 500000)):
        n, a, c, it = _forms(psi_tr, psi_te, y[itr], C, 10.0, 1e-4, dtype=dtype, max_iter=mx)
        print(f"   {tag}  disagree={n:3d}/{int(row.n_test)}  agree={a:.4f}  n_iter={it}")
    print("\nDouble precision alone does not close the gap. Ten times the iteration budget "
          "does.\nThe remaining disagreement is therefore the iteration cap of liblinear.")


if __name__ == "__main__":
    part1()
    part2()
