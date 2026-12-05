"""Shared loading, indexing and evaluation code.

Every model produces two score matrices:
  S_ctd  (n_compounds x n_diseases)  - how likely compound c treats disease d
  S_cic  (n_compounds x n_compounds) - how likely c1 and c2 interact (symmetric)
and the same evaluation is applied to all of them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)


@dataclass
class Data:
    nodes: pd.DataFrame
    train: pd.DataFrame
    splits: dict
    compounds: np.ndarray        # node ids, ordered
    diseases: np.ndarray
    c_pos: dict                  # compound id -> row
    d_pos: dict                  # disease id -> column


def load() -> Data:
    nodes = pd.read_parquet(PROC / "nodes.parquet")
    train = pd.read_parquet(PROC / "splits" / "train.parquet")
    splits = {k: pd.read_parquet(PROC / "splits" / f"{k}.parquet")
              for k in ["ctd_valid", "ctd_test", "cic_valid", "cic_test"]}
    compounds = nodes.loc[nodes.kind == "Compound", "id"].values
    diseases = nodes.loc[nodes.kind == "Disease", "id"].values
    return Data(nodes, train, splits, compounds, diseases,
                {c: i for i, c in enumerate(compounds)},
                {d: i for i, d in enumerate(diseases)})


# ---------------------------------------------------------------------------
# helpers to turn edge lists into (row, col) index arrays
def ctd_pairs(data: Data, df: pd.DataFrame):
    return (df["head"].map(data.c_pos).values, df["tail"].map(data.d_pos).values)


def cic_pairs(data: Data, df: pd.DataFrame):
    return (df["head"].map(data.c_pos).values, df["tail"].map(data.c_pos).values)


def _ranks(scores_rows: np.ndarray, true_cols: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """Filtered rank of the true column in each row (ties counted half)."""
    s = scores_rows.astype(np.float64).copy()
    true = s[np.arange(len(s)), true_cols]
    s[filt] = -np.inf
    s[np.arange(len(s)), true_cols] = true
    higher = (s > true[:, None]).sum(1)
    ties = (s == true[:, None]).sum(1) - 1
    return 1 + higher + ties / 2


def _rank_metrics(ranks: np.ndarray) -> dict:
    return {"MRR": float(np.mean(1 / ranks)),
            "Hits@1": float(np.mean(ranks <= 1)),
            "Hits@10": float(np.mean(ranks <= 10)),
            "Hits@50": float(np.mean(ranks <= 50)),
            "MeanRank": float(np.mean(ranks))}


def eval_ctd(S: np.ndarray, data: Data, part: str = "test") -> dict:
    """Drug repurposing: for every held-out (drug, disease) pair rank the true
    drug among all 1,541 drugs for that disease (filtered setting), and compute
    AUROC / AUPRC over every drug-disease pair not known in other splits."""
    nC, nD = S.shape
    known = np.zeros((nC, nD), bool)
    tr = data.train[data.train.relation == "CtD"]
    for df in [tr, data.splits["ctd_valid"], data.splits["ctd_test"]]:
        r, c = ctd_pairs(data, df)
        known[r, c] = True
    r, c = ctd_pairs(data, data.splits[f"ctd_{part}"])
    pos = np.zeros_like(known)
    pos[r, c] = True
    other = known & ~pos

    # rank compounds for each disease  ->  work on S.T (disease rows)
    ranks = _ranks(S.T[c], r, other.T[c])
    out = _rank_metrics(ranks)
    cand = ~other
    out["AUROC"] = float(roc_auc_score(pos[cand], S[cand]))
    out["AUPRC"] = float(average_precision_score(pos[cand], S[cand]))
    out["AUPRC_random"] = float(pos[cand].mean())
    return out


def _ddi_negatives(data: Data, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    known = set()
    for df in [data.train[data.train.relation == "CiC"],
               data.splits["cic_valid"], data.splits["cic_test"]]:
        r, c = cic_pairs(data, df)
        known.update(zip(r, c)); known.update(zip(c, r))
    all_ddi = pd.concat([data.train[data.train.relation == "CiC"],
                         data.splits["cic_valid"], data.splits["cic_test"]])
    pool = np.unique(np.r_[cic_pairs(data, all_ddi)])  # drugs present in DrugBank DDI
    rng = np.random.default_rng(seed)
    neg = []
    while len(neg) < n:
        a, b = rng.choice(pool, 2, replace=False)
        if (a, b) not in known:
            neg.append((a, b)); known.add((a, b)); known.add((b, a))
    neg = np.array(neg)
    return neg[:, 0], neg[:, 1]


def eval_cic(S: np.ndarray, data: Data, part: str = "test") -> dict:
    """Drug-drug interaction: AUROC / AUPRC of held-out interactions vs the
    same number of never-reported drug pairs, plus filtered ranking of the
    partner drug among all drugs."""
    n = S.shape[0]
    known = np.zeros((n, n), bool)
    for df in [data.train[data.train.relation == "CiC"],
               data.splits["cic_valid"], data.splits["cic_test"]]:
        r, c = cic_pairs(data, df)
        known[r, c] = known[c, r] = True
    r, c = cic_pairs(data, data.splits[f"cic_{part}"])
    pos = np.zeros_like(known)
    pos[r, c] = pos[c, r] = True
    other = known & ~pos
    np.fill_diagonal(other, True)

    ranks = []
    for a, b in [(r, c), (c, r)]:
        for i in range(0, len(a), 2000):
            aa, bb = a[i:i + 2000], b[i:i + 2000]
            ranks.append(_ranks(S[aa], bb, other[aa]))
    out = _rank_metrics(np.concatenate(ranks))
    nr, nc = _ddi_negatives(data, len(r), seed=0 if part == "test" else 1)
    y = np.r_[np.ones(len(r)), np.zeros(len(nr))]
    s = np.r_[S[r, c], S[nr, nc]]
    out["AUROC"] = float(roc_auc_score(y, s))
    out["AUPRC"] = float(average_precision_score(y, s))
    return out


def save_scores(name: str, S_ctd: np.ndarray, S_cic: np.ndarray) -> None:
    np.save(ART / f"scores_{name}_ctd.npy", S_ctd.astype(np.float32))
    np.save(ART / f"scores_{name}_cic.npy", S_cic.astype(np.float32))


def report(name: str, S_ctd: np.ndarray, S_cic: np.ndarray, data: Data, extra=None) -> dict:
    res = {"model": name,
           "ctd_valid": eval_ctd(S_ctd, data, "valid"), "ctd_test": eval_ctd(S_ctd, data, "test"),
           "cic_valid": eval_cic(S_cic, data, "valid"), "cic_test": eval_cic(S_cic, data, "test")}
    if extra:
        res.update(extra)
    (ART / f"metrics_{name}.json").write_text(json.dumps(res, indent=2))
    print(f"[{name}] CtD test  MRR={res['ctd_test']['MRR']:.3f} H@10={res['ctd_test']['Hits@10']:.3f} "
          f"AUROC={res['ctd_test']['AUROC']:.3f} AUPRC={res['ctd_test']['AUPRC']:.3f}")
    print(f"[{name}] DDI test  MRR={res['cic_test']['MRR']:.3f} H@10={res['cic_test']['Hits@10']:.3f} "
          f"AUROC={res['cic_test']['AUROC']:.3f} AUPRC={res['cic_test']['AUPRC']:.3f}")
    return res
