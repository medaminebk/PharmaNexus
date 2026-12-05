"""Step 3d - Hybrid model: learned stacking of metapath features and model scores.

The hand-weighted metapath heuristic (baselines.py) and the embeddings each
capture part of the signal.  Following Rephetio (Himmelstein et al., eLife
2017), this model computes the degree-weighted path count (DWPC) of several
biologically meaningful metapaths and lets a logistic regression learn how
much each one matters, together with the scores of the trained models
(KG embeddings, R-GCN) and node popularity.

Leakage control
  * DWPC features are computed on the TRAINING graph only.
  * The regression is fitted on the VALIDATION pairs (never seen by the
    embeddings) against random unknown pairs; test pairs are never used.
  * The validation metrics reported for this model are cross-fitted (5 folds:
    fit on 4/5 of the validation pairs, rank the remaining 1/5), so model
    selection in evaluate_all.py stays fair.

Run after baselines.py, train_kge.py and train_rgcn.py:  python hybrid.py
"""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import ART, cic_pairs, ctd_pairs, eval_cic, eval_ctd, load, report, save_scores

W = 0.5          # degree damping exponent (Hetionet uses 0.4)
N_NEG = 20       # random negatives per positive when fitting
FOLDS = 5
MODEL_FEATS = ["TransE", "DistMult", "ComplEx", "RotatE", "RGCN"]


def adj(data, rel, rows, cols, symmetric=False):
    df = data.train[data.train.relation == rel]
    r, c = df["head"].map(rows).values, df["tail"].map(cols).values
    m = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(len(rows), len(cols))).tocsr()
    return ((m + m.T) > 0).astype(float) if symmetric else m


def d(m):
    """D_row^-w  M  D_col^-w : down-weights paths through hub nodes."""
    dr = np.asarray(m.sum(1)).ravel(); dc = np.asarray(m.sum(0)).ravel()
    dr[dr == 0] = 1; dc[dc == 0] = 1
    return sp.diags(dr ** -W) @ m @ sp.diags(dc ** -W)


def dense(m):
    return np.asarray(m.todense() if sp.issparse(m) else m, dtype=np.float32)


def rn(S):
    return (rankdata(S.ravel()).reshape(S.shape) / S.size).astype(np.float32)


def build_features(data):
    nodes = data.nodes
    C, D = data.c_pos, data.d_pos
    idx = {k: {x: i for i, x in enumerate(nodes.loc[nodes.kind == k, "id"])}
           for k in ["Gene", "Side Effect", "Pharmacologic Class"]}
    G, SE, PC = idx["Gene"], idx["Side Effect"], idx["Pharmacologic Class"]

    CtD, CpD = adj(data, "CtD", C, D), adj(data, "CpD", C, D)
    CrC, CiC = adj(data, "CrC", C, C, True), adj(data, "CiC", C, C, True)
    CbG, CuG, CdG = adj(data, "CbG", C, G), adj(data, "CuG", C, G), adj(data, "CdG", C, G)
    DaG, DuG, DdG = adj(data, "DaG", D, G), adj(data, "DuG", D, G), adj(data, "DdG", D, G)
    DrD, GiG = adj(data, "DrD", D, D, True), adj(data, "GiG", G, G, True)
    CcSE, PCiC = adj(data, "CcSE", C, SE), adj(data, "PCiC", PC, C)

    tD = d(CtD)
    ctd = {  # Compound -> Disease metapaths
        "CbGaD": d(CbG) @ d(DaG).T,
        "CuGdD": d(CuG) @ d(DdG).T,
        "CdGuD": d(CdG) @ d(DuG).T,
        "CbGiGaD": d(CbG) @ d(GiG) @ d(DaG).T,
        "CrCtD": d(CrC) @ tD,
        "CbGbCtD": d(CbG) @ d(CbG).T @ tD,
        "CiPCiCtD": d(PCiC).T @ d(PCiC) @ tD,
        "CcSEcCtD": d(CcSE) @ d(CcSE).T @ tD,
        "CtDrD": tD @ d(DrD),
        "CiCtD": d(CiC) @ tD,
        "CpD": CpD,
    }
    cic = {  # Compound -- Compound metapaths (symmetrised)
        "CrC": CrC,
        "CbGbC": d(CbG) @ d(CbG).T,
        "CiCiC": d(CiC) @ d(CiC),
        "CrCiC": d(CrC) @ d(CiC),
        "CiPCiCiC": d(PCiC).T @ d(PCiC) @ d(CiC),
        "CcSEcC": d(CcSE) @ d(CcSE).T,
        "CuGuC": d(CuG) @ d(CuG).T,
        "CdGdC": d(CdG) @ d(CdG).T,
        "CbGiGbC": d(CbG) @ d(GiG) @ d(CbG).T,
    }
    F_ctd = {k: np.arcsinh(100 * dense(v)) for k, v in ctd.items()}   # squash the long tail
    F_cic = {}
    for k, v in cic.items():
        M = dense(v)
        F_cic[k] = np.arcsinh(100 * (M + M.T) / 2)

    # popularity in the training graph
    dc, dd = np.asarray(CtD.sum(1)).ravel(), np.asarray(CtD.sum(0)).ravel()
    F_ctd["pop_drug"] = np.repeat(np.log1p(dc)[:, None], len(D), 1).astype(np.float32)
    F_ctd["pop_disease"] = np.repeat(np.log1p(dd)[None, :], len(C), 0).astype(np.float32)
    di = np.log1p(np.asarray(CiC.sum(1)).ravel())
    F_cic["popularity"] = (di[:, None] + di[None, :]).astype(np.float32)

    # scores of the trained models (rank-normalised, so scales are comparable)
    for m in MODEL_FEATS:
        p = ART / f"scores_{m}_ctd.npy"
        if p.exists():
            F_ctd[m] = rn(np.load(p))
            F_cic[m] = rn(np.load(ART / f"scores_{m}_cic.npy"))
    return F_ctd, F_cic


def known_mask(shape, pairs_list, symmetric):
    k = np.zeros(shape, bool)
    for r, c in pairs_list:
        k[r, c] = True
        if symmetric:
            k[c, r] = True
    if symmetric:
        np.fill_diagonal(k, True)
    return k


def fit(F, pos, known, rng):
    """Logistic regression: positive pairs vs random pairs that are not known."""
    names = list(F)
    shape = F[names[0]].shape
    r, c = pos
    nr = rng.integers(0, shape[0], len(r) * N_NEG * 2)
    nc = rng.integers(0, shape[1], len(r) * N_NEG * 2)
    ok = ~known[nr, nc]
    nr, nc = nr[ok][: len(r) * N_NEG], nc[ok][: len(r) * N_NEG]
    X = np.stack([np.r_[F[n][r, c], F[n][nr, nc]] for n in names], 1)
    y = np.r_[np.ones(len(r)), np.zeros(len(nr))]
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(sc.transform(X), y)
    w = lr.coef_[0] / sc.scale_
    S = sum(w[i] * F[n] for i, n in enumerate(names)).astype(np.float32)
    return S, dict(zip(names, lr.coef_[0].round(3).tolist()))


def run_task(F, data, task, rng):
    sym = task == "cic"
    pairs = cic_pairs if sym else ctd_pairs
    rel = "CiC" if sym else "CtD"
    shape = F[next(iter(F))].shape
    tr = pairs(data, data.train[data.train.relation == rel])
    va = pairs(data, data.splits[f"{task}_valid"])
    known = known_mask(shape, [tr, va], sym)

    S, coefs = fit(F, va, known, rng)

    # cross-fitted validation metrics (fit on 4 folds, evaluate the 5th)
    va_df = data.splits[f"{task}_valid"].reset_index(drop=True)
    fold = rng.permutation(len(va_df)) % FOLDS
    per_fold = []
    for k in range(FOLDS):
        fit_df, hold_df = va_df[fold != k], va_df[fold == k]
        S_k, _ = fit(F, pairs(data, fit_df), known, rng)
        # the other folds act as known edges, as in the regular filtered setting
        tr_k = pd.concat([data.train, fit_df.assign(relation=rel)], ignore_index=True)
        data_k = replace(data, train=tr_k, splits={**data.splits, f"{task}_valid": hold_df})
        ev = eval_cic if sym else eval_ctd
        per_fold.append((len(hold_df), ev(S_k, data_k, "valid")))
    n = sum(w for w, _ in per_fold)
    cv = {m: sum(w * r[m] for w, r in per_fold) / n for m in per_fold[0][1]}
    return S, coefs, cv


def main():
    data = load()
    F_ctd, F_cic = build_features(data)
    print("repurposing features:", list(F_ctd))
    print("DDI features:", list(F_cic))
    rng = np.random.default_rng(0)
    S_ctd, coef_ctd, cv_ctd = run_task(F_ctd, data, "ctd", rng)
    S_cic, coef_cic, cv_cic = run_task(F_cic, data, "cic", rng)
    S_cic = (S_cic + S_cic.T) / 2

    save_scores("Hybrid", S_ctd, S_cic)
    res = report("Hybrid", S_ctd, S_cic, data,
                 extra={"coefficients_ctd": coef_ctd, "coefficients_cic": coef_cic})
    res["ctd_valid"], res["cic_valid"] = cv_ctd, cv_cic   # honest (cross-fitted) validation scores
    (ART / "metrics_Hybrid.json").write_text(json.dumps(res, indent=2))
    print("cross-fitted valid MRR: CtD %.3f  DDI %.3f" % (cv_ctd["MRR"], cv_cic["MRR"]))
    print("coefficients (standardised):")
    print(json.dumps({"repurposing": coef_ctd, "ddi": coef_cic}, indent=1))


if __name__ == "__main__":
    main()
