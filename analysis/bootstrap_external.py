"""Paired percentile bootstrap over test records for the external-validation experiment.

Run with:  python analysis/bootstrap_external.py

Reads (read-only):
  runs_mirror/results/external/*.npz      per-record predictions of the external suite
  results/tables/external_validation.csv  the aggregated table (used as a gate)
Writes:
  results/tables/external_bootstrap.csv
  results/tables/external_bootstrap_diffs.csv

Method
  Balanced accuracy (BA) of one seed = mean of per-class recall on the record-level
  y / y_pred arrays. The model score is the mean BA over the 5 seeds (r0..r4), which is
  the aggregation used by analyze_all.py (external() averages the per-seed fold rows).
  Gate: the seed-mean BA must reproduce the published values to one decimal before
  any bootstrap output is written.
  Bootstrap: B = 5000 replicates per direction. Each replicate draws test-record indices
  with replacement once (numpy default_rng(20261216), seeded separately for each direction)
  and applies them to every model and every seed of that direction. Replicates whose
  resampled test set has a single class are discarded for all models.
  Percentile 95% CI = 2.5th and 97.5th percentiles of the retained replicates.
"""
from __future__ import annotations

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
EXT_DIR = os.path.join(ROOT, "runs_mirror", "results", "external")
PUBLISHED = os.path.join(ROOT, "results", "tables", "external_validation.csv")
OUT_DIR = os.path.join(ROOT, "results", "tables")

B = 5000
SEED = 20261216
CI = (2.5, 97.5)
DIRECTIONS = [("common_chd", "common_hdc_ext"), ("common_hdc_ext", "common_chd")]
DIR_LABEL = {"common_chd->common_hdc_ext": "CHD -> HDC-ext", "common_hdc_ext->common_chd": "HDC-ext -> CHD"}
# Published values (percent, one decimal) that the gate must reproduce exactly.
GATE = {
    ("common_chd->common_hdc_ext", "VQC-Pauli-Z"): 85.4,
    ("common_chd->common_hdc_ext", "LR"): 83.9,
    ("common_hdc_ext->common_chd", "LR"): 78.0,
    ("common_hdc_ext->common_chd", "QGPC-RX"): 77.4,
    ("common_chd->common_hdc_ext", "VQC-RX"): 59.7,
    ("common_hdc_ext->common_chd", "VQC-RX"): 59.1,
}
FILE_RE = re.compile(r"^external__(.+?)__(.+)__to_(.+)__r(\d+)\.npz$")


def family_of(label: str) -> str:
    for fam in ("QSVM", "VQC", "QGPC"):
        if label.startswith(fam + "-"):
            return fam
    return "Classical"


def display_label(raw: str) -> str:
    # Match the labels used in external_validation.csv ("QGPC-Angle Encoding", ...).
    return raw.replace("Angle-Encoding", "Angle Encoding").replace("Strongly-Entangling", "Strongly Entangling")


def ba_from_counts(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Balanced accuracy along the last axis for 0/1 arrays y, p of shape (..., n)."""
    y = y.astype(bool)
    p = p.astype(bool)
    tp = (y & p).sum(-1)
    fn = (y & ~p).sum(-1)
    tn = (~y & ~p).sum(-1)
    fp = (~y & p).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * (tp / (tp + fn) + tn / (tn + fp))


def load_direction(train: str, test: str):
    """Return (y, index, {label: {seed: y_pred}}) for one direction; checks alignment."""
    y_ref = None
    idx_ref = None
    preds: dict = {}
    files = sorted(glob.glob(os.path.join(EXT_DIR, "*.npz")))
    n_files = 0
    for f in files:
        m = FILE_RE.match(os.path.basename(f))
        if not m or m.group(1) != train or m.group(3) != test:
            continue
        n_files += 1
        label = display_label(m.group(2))
        seed = int(m.group(4))
        z = np.load(f)
        y, idx, yp = z["y"], z["index"], z["y_pred"]
        if y_ref is None:
            y_ref, idx_ref = y.copy(), idx.copy()
        elif not (np.array_equal(y_ref, y) and np.array_equal(idx_ref, idx)):
            raise SystemExit(f"y/index mismatch in {f}; paired resampling is invalid")
        preds.setdefault(label, {})[seed] = yp.copy()
    if n_files == 0:
        raise SystemExit(f"no npz files for {train}->{test} in {EXT_DIR}")
    return y_ref, idx_ref, preds


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    published = pd.read_csv(PUBLISHED)
    published["direction"] = published["dataset"] + "->" + published["test_dataset"]
    published["label_csv"] = published["label"]

    bag_rows, diff_rows = [], []
    gate_lines = []

    for train, test in DIRECTIONS:
        direction = f"{train}->{test}"
        y, idx_ref, preds = load_direction(train, test)
        n = len(y)
        labels = sorted(preds)
        seeds = sorted(next(iter(preds.values())).keys())
        assert seeds == [0, 1, 2, 3, 4], seeds

        # Point estimates: seed-mean BA on the full test set (pipeline aggregation).
        # seed_lo/seed_hi keep the spread over the five seeds, which the interval does not cover.
        point, seed_lo, seed_hi = {}, {}, {}
        for lab in labels:
            per_seed = [ba_from_counts(y, preds[lab][s]) for s in seeds]
            point[lab] = 100.0 * float(np.mean(per_seed))
            seed_lo[lab] = 100.0 * float(np.min(per_seed))
            seed_hi[lab] = 100.0 * float(np.max(per_seed))

        # Gate against the published table and the ranking used in the paper.
        pub = published[published.direction == direction].set_index("label_csv")["balanced_accuracy"] * 100
        for lab in labels:
            if lab in pub.index:
                assert abs(pub[lab] - point[lab]) < 1e-6, (direction, lab, pub[lab], point[lab])
        for (d, lab), target in GATE.items():
            if d == direction:
                ok = round(point[lab], 1) == target
                gate_lines.append(f"{direction} {lab}: recomputed {point[lab]:.4f} -> {round(point[lab], 1)} "
                                  f"(published {target}) {'OK' if ok else 'FAIL'}")
                if not ok:
                    raise SystemExit("gate failed: " + gate_lines[-1])
        best_overall = max(point, key=point.get)
        best_q = {fam: max([l for l in labels if family_of(l) == fam], key=point.get) for fam in ("QSVM", "VQC", "QGPC")}
        best_cl = max([l for l in labels if family_of(l) == "Classical"], key=point.get)
        gate_lines.append(f"{direction} best overall {best_overall} {point[best_overall]:.2f}; "
                          f"best classical {best_cl} {point[best_cl]:.2f}; "
                          + "; ".join(f"best {f} {l} {point[l]:.2f}" for f, l in best_q.items()))

        # Bootstrap: one index draw per replicate, shared by all models and seeds.
        rng = np.random.default_rng(SEED)
        IDX = rng.integers(0, n, size=(B, n))
        yb = y[IDX]                                  # (B, n)
        n_pos = yb.sum(axis=1)
        keep = (n_pos > 0) & (n_pos < n)             # both classes present
        n_discarded = int((~keep).sum())
        yb = yb[keep]
        IDXk = IDX[keep]

        boot = {}
        for lab in labels:
            acc = np.zeros(len(IDXk))
            for s in seeds:
                acc += ba_from_counts(yb, preds[lab][s][IDXk])
            boot[lab] = 100.0 * acc / len(seeds)

        for lab in labels:
            lo, hi = np.percentile(boot[lab], CI)
            bag_rows.append({"direction": DIR_LABEL[direction], "model": lab, "family": family_of(lab),
                             "balanced_accuracy": round(point[lab], 4), "ci_low": round(lo, 4),
                             "ci_high": round(hi, 4),
                             "seed_min": round(seed_lo[lab], 4), "seed_max": round(seed_hi[lab], 4),
                             "rank": 1 + sorted(point.values(), reverse=True).index(point[lab]),
                             "n_test": n, "B_retained": int(keep.sum()),
                             "B_discarded_single_class": n_discarded})

        def add_diff(a: str, b: str, role: str):
            d_point = point[a] - point[b]
            d_boot = boot[a] - boot[b]
            lo, hi = np.percentile(d_boot, CI)
            diff_rows.append({"direction": DIR_LABEL[direction], "model_a": a, "model_b": b,
                              "diff": round(d_point, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                              "frac_positive": round(float((d_boot > 0).mean()), 4),
                              "B_retained": int(keep.sum()), "role": role})

        if direction == "common_chd->common_hdc_ext":
            add_diff(best_overall, best_cl, "main: best overall minus best classical")
        else:
            add_diff("LR", "QGPC-RX", "main: LR minus best quantum (QGPC-RX)")
        for fam in ("QSVM", "QGPC"):
            add_diff(best_q[fam], "LR", f"best {fam} minus LR")

    bag = pd.DataFrame(bag_rows)
    diffs = pd.DataFrame(diff_rows)
    bag.to_csv(os.path.join(OUT_DIR, "external_bootstrap.csv"), index=False)
    diffs.to_csv(os.path.join(OUT_DIR, "external_bootstrap_diffs.csv"), index=False)

    print("GATE / RANKING")
    for line in gate_lines:
        print("  " + line)
    print("BOOTSTRAP discarded (single-class) replicates per direction:",
          bag.groupby("direction").B_discarded_single_class.first().to_dict())
    print("wrote", os.path.join(OUT_DIR, "external_bootstrap.csv"))
    print("wrote", os.path.join(OUT_DIR, "external_bootstrap_diffs.csv"))


if __name__ == "__main__":
    main()
