"""Step 2 - Explore the knowledge graph: degrees, hubs (PageRank),
communities (Louvain) and paths (are drug-disease treatment pairs closer
than random pairs?).  Writes figures + tables used by the report and app."""
import json

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from networkx.algorithms.community import louvain_communities, modularity
from scipy.sparse.csgraph import shortest_path
from sklearn.metrics import normalized_mutual_info_score

from common import ART, PROC
from style import INK2, MUTED, SERIES, plt

FIG = ART / "figures"
FIG.mkdir(exist_ok=True)
REL_NAMES = {"CtD": "treats", "CpD": "palliates", "CrC": "resembles", "CbG": "binds",
             "CuG": "upregulates", "CdG": "downregulates", "CcSE": "causes",
             "PCiC": "includes", "DaG": "associates", "DuG": "upregulates",
             "DdG": "downregulates", "DrD": "resembles", "DpS": "presents",
             "DlA": "localizes", "GiG": "interacts", "GpPW": "participates",
             "CiC": "interacts (DDI)"}


def draw_schema(meta, kind):
    """One line per pair of node types, all relations between them listed on it."""
    P = {"Compound": (-1.0, 0.0), "Disease": (1.0, 0.0), "Gene": (0.0, 1.0),
         "Pathway": (1.0, 1.75), "Side Effect": (-2.0, 1.0), "Pharmacologic Class": (-2.0, -1.0),
         "Symptom": (2.0, -1.0), "Anatomy": (2.0, 1.0)}
    COLORS = dict(zip(["Compound", "Disease", "Gene", "Side Effect", "Pathway",
                       "Pharmacologic Class", "Anatomy", "Symptom"], SERIES))
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.set_axis_off()
    for (a, b), g in meta.groupby(["hk", "tk"]):
        lab = "\n".join(f"{REL_NAMES[r.relation]}  {r.n:,}" for r in g.itertuples())
        key = any(g.relation.isin(["CtD", "CiC"]))
        (x1, y1), (x2, y2) = P[a], P[b]
        if a == b:
            ox, oy = {"Compound": (0.4, -0.55), "Disease": (-0.4, -0.55), "Gene": (0, 0.42)}[a]
            ax.plot([x1, x1 + ox], [y1, y1 + oy], color=SERIES[0] if key else MUTED, lw=2 if key else 1, zorder=1)
            ax.text(x1 + ox, y1 + oy - (0.04 if oy < 0 else -0.04), f"↺ {lab}", ha="center",
                    va="top" if oy < 0 else "bottom", fontsize=8, color=INK2)
            continue
        ax.plot([x1, x2], [y1, y2], color=SERIES[0] if key else MUTED, lw=2.2 if key else 1, zorder=1)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, lab, ha="center", va="center", fontsize=8, color=INK2,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fcfcfb", ec="#e1e0d9", lw=0.6), zorder=2)
    for k, (x, y) in P.items():
        ax.scatter([x], [y], s=900, color=COLORS[k], zorder=3, edgecolors="#fcfcfb", linewidths=2)
        ax.text(x, y + 0.17, f"{k} ({(kind == k).sum():,})", ha="center", va="bottom", fontsize=9,
                fontweight="bold", color="#0b0b0b", zorder=4)
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-1.35, 2.1)
    ax.set_title("Knowledge graph schema: node types (count) and relations (edge count)")
    fig.tight_layout(); fig.savefig(FIG / "schema.png"); plt.close(fig)


def main():
    nodes = pd.read_parquet(PROC / "nodes.parquet")
    edges = pd.read_parquet(PROC / "edges.parquet")
    nid = dict(zip(nodes.id, nodes.idx))
    kind = nodes.kind.values
    name = nodes.name.values
    N = len(nodes)
    h, t = edges["head"].map(nid).values, edges["tail"].map(nid).values
    A = sp.coo_matrix((np.ones(len(h)), (h, t)), shape=(N, N)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)
    deg = np.asarray(A.sum(1)).ravel()

    # ---------------- 1. global statistics ----------------
    n_cc, labels = sp.csgraph.connected_components(A, directed=False)
    stats = {
        "nodes": int(N), "edges": int(len(edges)),
        "node_types": nodes.kind.value_counts().to_dict(),
        "relations": {f"{r} ({REL_NAMES[r]})": int(c) for r, c in edges.relation.value_counts().items()},
        "density": float(A.nnz / (N * (N - 1))),
        "mean_degree": float(deg.mean()), "median_degree": float(np.median(deg)),
        "connected_components": int(n_cc),
        "largest_component_share": float(np.bincount(labels).max() / N),
        "mean_degree_by_type": {k: float(deg[kind == k].mean()) for k in np.unique(kind)},
    }

    # ---------------- 2. degree distribution ----------------
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for i, k in enumerate(["Compound", "Disease", "Gene", "Side Effect"]):
        d = np.sort(deg[kind == k])
        ccdf = 1 - np.arange(len(d)) / len(d)
        ax.loglog(d, ccdf, color=SERIES[i], label=k)
        ax.annotate(k, (d[-1], ccdf[-1]), xytext=(4, 0), textcoords="offset points",
                    color=INK2, fontsize=9, va="center")
    ax.set_xlabel("Degree k"); ax.set_ylabel("P(degree ≥ k)")
    ax.set_title("Degree distribution (CCDF) by node type")
    ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / "degree_distribution.png"); plt.close(fig)

    # ---------------- 3. hubs with PageRank ----------------
    G = nx.from_scipy_sparse_array(A)
    pr = nx.pagerank(G, alpha=0.85)
    nodes["degree"] = deg.astype(int)
    nodes["pagerank"] = nodes.idx.map(pr)
    top = (nodes.sort_values("pagerank", ascending=False)
           .groupby("kind").head(10)[["kind", "name", "degree", "pagerank"]])
    top.to_csv(ART / "top_nodes.csv", index=False)
    nodes[["id", "degree", "pagerank"]].to_parquet(ART / "node_centrality.parquet", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, k, col in [(axes[0], "Compound", SERIES[0]), (axes[1], "Disease", SERIES[1])]:
        tk = nodes[nodes.kind == k].nlargest(12, "pagerank")[::-1]
        ax.barh(tk.name, tk.pagerank * 1e4, color=col, height=0.7)
        ax.set_title(f"Top {k.lower()}s by PageRank"); ax.set_xlabel("PageRank × 10⁴")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", colors=INK2)
    fig.tight_layout(); fig.savefig(FIG / "pagerank_top.png"); plt.close(fig)

    # ---------------- 4. communities ----------------
    def sub(rel):
        e = edges[edges.relation == rel]
        return e["head"].values, e["tail"].values

    comp = nodes[nodes.kind == "Compound"]
    # drug network: structural similarity + shared protein targets (>=2)
    cb = edges[edges.relation == "CbG"]
    cpos = {c: i for i, c in enumerate(comp.id)}
    genes = {g: i for i, g in enumerate(cb["tail"].unique())}
    B = sp.coo_matrix((np.ones(len(cb)), (cb["head"].map(cpos), cb["tail"].map(genes))),
                      shape=(len(cpos), len(genes))).tocsr()
    shared = (B @ B.T).tocoo()
    Gd = nx.Graph()
    Gd.add_nodes_from(comp.id)
    for i, j, w in zip(shared.row, shared.col, shared.data):
        if i < j and w >= 2:
            Gd.add_edge(comp.id.iloc[i], comp.id.iloc[j], weight=float(w))
    for a, b in zip(*sub("CrC")):
        Gd.add_edge(a, b, weight=Gd.get_edge_data(a, b, {"weight": 0})["weight"] + 2.0)
    Gd.remove_nodes_from([n for n in list(Gd) if Gd.degree(n) == 0])
    comms = louvain_communities(Gd, weight="weight", seed=0, resolution=1.0)
    comms = sorted(comms, key=len, reverse=True)
    drug_comm = {n: i for i, c in enumerate(comms) for n in c}
    stats["drug_network"] = {"nodes": Gd.number_of_nodes(), "edges": Gd.number_of_edges(),
                             "communities": len(comms),
                             "modularity": float(modularity(Gd, comms, weight="weight"))}
    # does the community structure recover pharmacologic classes?
    pc = edges[edges.relation == "PCiC"].drop_duplicates("tail")
    pcmap = dict(zip(pc["tail"], pc["head"]))
    both = [n for n in drug_comm if n in pcmap]
    stats["drug_network"]["NMI_vs_pharmacologic_class"] = float(
        normalized_mutual_info_score([pcmap[n] for n in both], [drug_comm[n] for n in both]))

    # describe each large community by its most frequent pharmacologic classes
    pcname = dict(zip(nodes.id, nodes.name))
    desc = []
    for i, c in enumerate(comms[:12]):
        cls = pd.Series([pcname[pcmap[n]] for n in c if n in pcmap]).value_counts().head(3)
        ex = sorted(c, key=lambda n: -Gd.degree(n))[:5]
        desc.append({"community": i, "size": len(c),
                     "top_classes": "; ".join(cls.index), "example_drugs": ", ".join(pcname[n] for n in ex)})
    pd.DataFrame(desc).to_csv(ART / "drug_communities_summary.csv", index=False)
    pd.DataFrame({"id": list(drug_comm), "community": list(drug_comm.values())}).to_parquet(
        ART / "drug_communities.parquet", index=False)

    # disease network: shared associated genes (Jaccard) + DrD edges
    da = edges[edges.relation == "DaG"]
    gsets = da.groupby("head")["tail"].apply(set).to_dict()
    Gs = nx.Graph()
    dis = list(gsets)
    for i, a in enumerate(dis):
        for b in dis[i + 1:]:
            j = len(gsets[a] & gsets[b]) / len(gsets[a] | gsets[b])
            if j >= 0.05:
                Gs.add_edge(a, b, weight=j)
    for a, b in zip(*sub("DrD")):
        Gs.add_edge(a, b, weight=Gs.get_edge_data(a, b, {"weight": 0})["weight"] + 0.2)
    dcomms = sorted(louvain_communities(Gs, weight="weight", seed=0), key=len, reverse=True)
    stats["disease_network"] = {"nodes": Gs.number_of_nodes(), "edges": Gs.number_of_edges(),
                                "communities": len(dcomms),
                                "modularity": float(modularity(Gs, dcomms, weight="weight"))}
    pd.DataFrame([{"community": i, "size": len(c), "diseases": ", ".join(sorted(pcname[n] for n in c))}
                  for i, c in enumerate(dcomms)]).to_csv(ART / "disease_communities.csv", index=False)
    pd.DataFrame({"id": [n for c in dcomms for n in c],
                  "community": [i for i, c in enumerate(dcomms) for _ in c]}).to_parquet(
        ART / "disease_communities.parquet", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    sizes = [len(c) for c in comms[:25]]
    ax.bar(range(len(sizes)), sizes, color=SERIES[0], width=0.75)
    ax.set_xlabel("Drug community (Louvain), sorted by size"); ax.set_ylabel("Number of drugs")
    ax.set_title(f"Drug communities: {len(comms)} found, modularity "
                 f"{stats['drug_network']['modularity']:.2f}")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "drug_communities.png"); plt.close(fig)

    # ---------------- 5. paths: treats pairs vs random pairs ----------------
    noctd = edges[edges.relation != "CtD"]
    h2, t2 = noctd["head"].map(nid).values, noctd["tail"].map(nid).values
    A2 = sp.coo_matrix((np.ones(len(h2)), (h2, t2)), shape=(N, N)).tocsr()
    A2 = ((A2 + A2.T) > 0).astype(np.float32)
    ctd = edges[edges.relation == "CtD"]
    c_ids = np.where(kind == "Compound")[0]; d_ids = np.where(kind == "Disease")[0]
    rng = np.random.default_rng(0)
    pos = list(zip(ctd["head"].map(nid), ctd["tail"].map(nid)))
    posset = set(pos)
    rnd = []
    while len(rnd) < len(pos):
        p = (rng.choice(c_ids), rng.choice(d_ids))
        if p not in posset:
            rnd.append(p)
    srcs = np.unique([p[0] for p in pos + rnd])
    D = shortest_path(A2, unweighted=True, indices=srcs, directed=False)
    row = {s: i for i, s in enumerate(srcs)}
    lp = np.array([D[row[a], b] for a, b in pos]); lr = np.array([D[row[a], b] for a, b in rnd])
    stats["shortest_path"] = {"treats_mean": float(lp.mean()), "random_mean": float(lr.mean()),
                              "treats_dist": {int(k): int(v) for k, v in zip(*np.unique(lp, return_counts=True))},
                              "random_dist": {int(k): int(v) for k, v in zip(*np.unique(lr, return_counts=True))}}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ks = np.arange(1, int(max(lp.max(), lr.max())) + 1)
    w = 0.38
    ax.bar(ks - w / 2 - 0.01, [np.mean(lp == k) * 100 for k in ks], w, color=SERIES[0], label="Known treatment pairs")
    ax.bar(ks + w / 2 + 0.01, [np.mean(lr == k) * 100 for k in ks], w, color=SERIES[1], label="Random drug–disease pairs")
    ax.set_xticks(ks); ax.set_xlabel("Shortest path length (hops, 'treats' edges removed)")
    ax.set_ylabel("% of pairs"); ax.legend()
    ax.set_title("Treated diseases sit closer to their drugs in the graph")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "shortest_paths.png"); plt.close(fig)

    # ---------------- 6. schema (metagraph) ----------------
    nk = nodes.set_index("id").kind
    meta = edges.assign(hk=edges["head"].map(nk), tk=edges["tail"].map(nk)) \
        .groupby(["hk", "relation", "tk"]).size().reset_index(name="n")
    meta.to_csv(ART / "metagraph.csv", index=False)
    draw_schema(meta, kind)

    (ART / "graph_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k not in ("relations",)}, indent=1)[:3000])


if __name__ == "__main__":
    main()
