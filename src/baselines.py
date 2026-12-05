"""Non-learned graph baselines.

1. Preferential attachment (degree product) - "popular drugs treat popular
   diseases"; any learned model must beat it.
2. Metapath heuristic (DWPC-style, Himmelstein et al. 2017): degree-damped
   path counts along biologically meaningful metapaths, e.g.
   Compound-binds-Gene-associates-Disease.  For DDI: Adamic-Adar on the
   interaction graph + shared targets + structural similarity.
"""
import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata

from common import load, report, save_scores


def adj(data, rel, rows, cols, symmetric=False):
    df = data.train[data.train.relation == rel]
    r = df["head"].map(rows).values
    c = df["tail"].map(cols).values
    m = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(len(rows), len(cols))).tocsr()
    if symmetric:
        m = ((m + m.T) > 0).astype(float)
    return m


def damp(m, w=0.5):
    """D_row^-w  M  D_col^-w : down-weights paths through hub nodes."""
    dr = np.asarray(m.sum(1)).ravel(); dc = np.asarray(m.sum(0)).ravel()
    dr[dr == 0] = 1; dc[dc == 0] = 1
    return sp.diags(dr ** -w) @ m @ sp.diags(dc ** -w)


def rnorm(x):
    x = np.asarray(x.todense() if sp.issparse(x) else x, dtype=float)
    return rankdata(x.ravel()).reshape(x.shape) / x.size


def main():
    data = load()
    nodes = data.nodes
    C, D = data.c_pos, data.d_pos
    G = {g: i for i, g in enumerate(nodes.loc[nodes.kind == "Gene", "id"])}
    SE = {s: i for i, s in enumerate(nodes.loc[nodes.kind == "Side Effect", "id"])}
    PC = {p: i for i, p in enumerate(nodes.loc[nodes.kind == "Pharmacologic Class", "id"])}

    CtD = adj(data, "CtD", C, D)
    CrC = adj(data, "CrC", C, C, symmetric=True)
    CbG = adj(data, "CbG", C, G)
    DaG = adj(data, "DaG", D, G)
    DrD = adj(data, "DrD", D, D, symmetric=True)
    CcSE = adj(data, "CcSE", C, SE)
    PCiC = adj(data, "PCiC", PC, C)
    CiC = adj(data, "CiC", C, C, symmetric=True)

    # ---- 1. preferential attachment ------------------------------------
    degC = np.asarray(CtD.sum(1)).ravel() + np.asarray(CbG.sum(1)).ravel() * 0.01 + 1
    degD = np.asarray(CtD.sum(0)).ravel() + 1
    S_ctd = np.outer(degC, degD)
    dd = np.asarray(CiC.sum(1)).ravel() + 1
    S_cic = np.outer(dd, dd)
    save_scores("pref_attach", S_ctd, S_cic)
    report("pref_attach", S_ctd, S_cic, data)

    # ---- 2. metapath (DWPC-style) heuristic ----------------------------
    tD = damp(CtD)
    feats = [
        damp(CrC) @ tD,                         # C-resembles-C-treats-D
        damp(CbG) @ damp(DaG).T,                # C-binds-G-associates-D
        tD @ damp(DrD),                         # C-treats-D-resembles-D
        damp(CcSE) @ damp(CcSE).T @ tD,         # C-causes-SE-causedby-C-treats-D
        damp(PCiC).T @ damp(PCiC) @ tD,         # C-inclass-PC-includes-C-treats-D
    ]
    S_ctd = sum(rnorm(f) for f in feats) / len(feats)

    deg = np.asarray(CiC.sum(1)).ravel()
    aa = CiC @ sp.diags(1 / np.log(np.maximum(deg, 2))) @ CiC        # Adamic-Adar
    feats = [aa, damp(CbG) @ damp(CbG).T, CrC, damp(CcSE) @ damp(CcSE).T]
    w = [0.7, 0.1, 0.1, 0.1]
    S_cic = sum(wi * rnorm(f) for wi, f in zip(w, feats))
    S_cic = (S_cic + S_cic.T) / 2
    save_scores("metapath", S_ctd, S_cic)
    report("metapath", S_ctd, S_cic, data)


if __name__ == "__main__":
    main()
