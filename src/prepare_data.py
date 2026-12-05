"""Step 1 - Build the drug-centric biomedical knowledge graph.

Sources
  * Hetionet v1.0 (Himmelstein et al., eLife 2017): drugs, diseases, genes,
    side effects, symptoms, anatomy, pathways, pharmacologic classes.
  * DrugBank drug-drug interactions as distributed by Therapeutics Data
    Commons (TDC, "DrugBank" DDI task, 86 interaction types).
Both use DrugBank identifiers for drugs, so the DDI edges are merged
directly onto Hetionet Compound nodes.

Outputs (data/processed/)
  nodes.parquet          id, name, kind, idx
  edges.parquet          head, relation, tail  (whole graph, all edges)
  ddi_types.parquet      head, tail, description (for the app)
  splits/*.parquet       train / valid / test for the two target relations
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
(OUT / "splits").mkdir(parents=True, exist_ok=True)
SEED = 42

# Metaedges kept: everything that touches drugs or diseases, plus the gene
# layer (interactions + pathways) that connects them mechanistically.
# Gene-BiologicalProcess / Anatomy-Gene expression edges are dropped: they
# are 1.3M edges of mostly generic signal and would make the graph too big
# for a free cloud host.
RELATIONS = {
    "CtD": "treats",
    "CpD": "palliates",
    "CrC": "resembles",
    "CbG": "binds",
    "CuG": "upregulates",
    "CdG": "downregulates",
    "CcSE": "causes",
    "PCiC": "includes",
    "DaG": "associates",
    "DuG": "upregulates",
    "DdG": "downregulates",
    "DrD": "resembles",
    "DpS": "presents",
    "DlA": "localizes",
    "GiG": "interacts",
    "GpPW": "participates",
}


def main() -> None:
    nodes = pd.read_csv(RAW / "hetionet-nodes.tsv", sep="\t")
    edges = pd.read_csv(RAW / "hetionet-edges.sif.gz", sep="\t")
    edges = edges[edges.metaedge.isin(RELATIONS)].rename(
        columns={"source": "head", "metaedge": "relation", "target": "tail"}
    )[["head", "relation", "tail"]]

    # ---- DrugBank DDI ---------------------------------------------------
    ddi = pd.read_csv(RAW / "drugbank_ddi.tab", sep="\t")
    ddi["head"] = "Compound::" + ddi.ID1
    ddi["tail"] = "Compound::" + ddi.ID2
    compounds = set(nodes.loc[nodes.kind == "Compound", "id"])
    ddi = ddi[ddi["head"].isin(compounds) & ddi["tail"].isin(compounds)]
    # undirected, one row per unordered pair
    a, b = ddi["head"].values, ddi["tail"].values
    ddi["u"], ddi["v"] = np.where(a < b, a, b), np.where(a < b, b, a)
    ddi = ddi.drop_duplicates(["u", "v"])
    ddi[["head", "tail", "Map"]].rename(columns={"Map": "description"}).to_parquet(
        OUT / "ddi_types.parquet", index=False
    )
    ddi_edges = pd.DataFrame({"head": ddi.u, "relation": "CiC", "tail": ddi.v})

    graph = pd.concat([edges, ddi_edges], ignore_index=True)

    # keep only nodes that appear in the graph
    used = pd.unique(graph[["head", "tail"]].values.ravel())
    nodes = nodes[nodes.id.isin(used)].reset_index(drop=True)
    nodes["idx"] = np.arange(len(nodes))
    nodes.to_parquet(OUT / "nodes.parquet", index=False)
    graph.to_parquet(OUT / "edges.parquet", index=False)

    # ---- Splits for the two prediction tasks ----------------------------
    rng = np.random.default_rng(SEED)

    def split(df: pd.DataFrame, fr_valid: float, fr_test: float):
        perm = rng.permutation(len(df))
        n_te, n_va = int(len(df) * fr_test), int(len(df) * fr_valid)
        te, va, tr = perm[:n_te], perm[n_te:n_te + n_va], perm[n_te + n_va:]
        return df.iloc[tr], df.iloc[va], df.iloc[te]

    ctd = graph[graph.relation == "CtD"]
    cic = graph[graph.relation == "CiC"]
    # few treats edges -> use a larger test share for a stable estimate
    ctd_tr, ctd_va, ctd_te = split(ctd, 0.10, 0.20)
    cic_tr, cic_va, cic_te = split(cic, 0.10, 0.10)

    other = graph[~graph.relation.isin(["CtD", "CiC"])]
    train = pd.concat([other, ctd_tr, cic_tr], ignore_index=True)
    train.to_parquet(OUT / "splits" / "train.parquet", index=False)
    for name, df in [("ctd_valid", ctd_va), ("ctd_test", ctd_te),
                     ("cic_valid", cic_va), ("cic_test", cic_te)]:
        df.to_parquet(OUT / "splits" / f"{name}.parquet", index=False)

    # ---- Summary --------------------------------------------------------
    print("nodes:", len(nodes))
    print(nodes.kind.value_counts().to_string())
    print("edges:", len(graph))
    print(graph.relation.value_counts().to_string())
    print(f"CtD  train/valid/test: {len(ctd_tr)}/{len(ctd_va)}/{len(ctd_te)}")
    print(f"DDI  train/valid/test: {len(cic_tr)}/{len(cic_va)}/{len(cic_te)}")
    print("training triples:", len(train))


if __name__ == "__main__":
    main()
