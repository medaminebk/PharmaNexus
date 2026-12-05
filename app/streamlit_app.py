"""PharmaNexus - drug repurposing and drug-drug interaction prediction
with biomedical knowledge graphs."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from kg import DATA, KIND_COLOR, KG, REL, pyvis_html

APP_NAME = "PharmaNexus"
APP_TITLE = "Drug Repurposing & Drug–Drug Interaction Prediction with Knowledge Graphs"
st.set_page_config(page_title=f"{APP_NAME} · Knowledge-Graph Drug Intelligence", page_icon="🧬", layout="wide")
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
DISCLAIMER = ("Research prototype. Predictions are hypotheses generated "
              "from a knowledge graph, **not medical advice**.")

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2.2rem; max-width: 1250px;}
h1, h2, h3 {letter-spacing: -0.01em;}
section[data-testid="stSidebar"] {background: linear-gradient(180deg, #0f2a4a 0%, #13385f 100%);}
section[data-testid="stSidebar"] * {color: #e8eef6 !important;}
section[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,0.15);}
.brand {display:flex; align-items:center; gap:.6rem; margin:.2rem 0 .2rem;}
.brand .logo {font-size:1.9rem; line-height:1;}
.brand .name {font-size:1.45rem; font-weight:800; letter-spacing:.01em;}
.brand-tag {font-size:.78rem; opacity:.75; margin-bottom:1rem;}
.hero {background: linear-gradient(120deg, #0f2a4a 0%, #1f5fa8 60%, #2a78d6 100%);
       color:#fff; border-radius:18px; padding:2.1rem 2.3rem; margin-bottom:1.4rem;
       box-shadow: 0 8px 28px rgba(15,42,74,.18);}
.hero .eyebrow {text-transform:uppercase; font-size:.75rem; letter-spacing:.14em; opacity:.8; font-weight:600;}
.hero h1 {color:#fff; font-size:2.05rem; margin:.35rem 0 .6rem; line-height:1.2;}
.hero p {font-size:1.02rem; opacity:.93; max-width:860px; margin:0;}
.page-head {border-left:5px solid #2a78d6; padding:.25rem 0 .25rem 1rem; margin-bottom:1.1rem;}
.page-head .t {font-size:1.75rem; font-weight:800; color:#0b0b0b;}
.page-head .s {color:#52514e; font-size:.95rem; margin-top:.15rem;}
div[data-testid="stMetric"] {background:#fff; border:1px solid #e6e4dd; border-radius:14px;
       padding:.9rem 1rem; box-shadow:0 2px 8px rgba(0,0,0,.04);}
div[data-testid="stMetricValue"] {color:#0f2a4a; font-weight:800;}
.card {background:#fff; border:1px solid #e6e4dd; border-radius:14px; padding:1.1rem 1.2rem; height:100%;
       box-shadow:0 2px 8px rgba(0,0,0,.04);}
.card .ic {font-size:1.6rem;} .card .h {font-weight:700; margin:.35rem 0 .25rem; color:#0f2a4a;}
.card .b {color:#52514e; font-size:.9rem;}
.app-footer {margin-top:3rem; padding-top:1rem; border-top:1px solid #e6e4dd; color:#898781;
       font-size:.8rem; text-align:center;}
</style>
""", unsafe_allow_html=True)


def page_header(icon, title, subtitle=""):
    st.markdown(f'<div class="page-head"><div class="t">{icon} {title}</div>'
                f'<div class="s">{subtitle}</div></div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the knowledge graph…")
def get_kg() -> KG:
    return KG()


kg = get_kg()
metrics = pd.read_csv(DATA / "metrics.csv")
stats = json.loads((DATA / "graph_stats.json").read_text())
FIG = DATA / "figures"


def fig_style(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#fcfcfb",
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(family="system-ui, Segoe UI, sans-serif"),
                      legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(gridcolor="#e1e0d9", linecolor="#c3c2b7")
    fig.update_yaxes(gridcolor="#e1e0d9", linecolor="#c3c2b7")
    return fig


def node_picker(label, kind, key, default=None):
    df = kg.nodes[kg.nodes.kind == kind].sort_values("name")
    names = df.name.tolist()
    idx = names.index(default) if default in names else 0
    nm = st.selectbox(label, names, index=idx, key=key)
    return df.loc[df.name == nm, "id"].iloc[0]


def show_explanation(a, b, height=470):
    rows, summary, n = kg.explain(a, b)
    if not rows:
        st.info("No 2- or 3-hop path connects these two entities.")
        return
    st.caption(f"{n:,} paths of length 2–3 connect **{kg.name[a]}** and **{kg.name[b]}**. "
               "Each path is weighted by the inverse square-root degree of the nodes it passes through, "
               "so specific links (a rare shared target) count more than generic ones (a hub gene).")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.dataframe(pd.DataFrame(rows)[["path", "weight"]].rename(columns={"weight": "evidence (%)"}),
                     hide_index=True, use_container_width=True,
                     column_config={"evidence (%)": st.column_config.ProgressColumn(format="%.1f", min_value=0,
                                                                                    max_value=max(r["weight"] for r in rows))})
    with c2:
        st.dataframe(summary.head(8), hide_index=True, use_container_width=True,
                     column_config={"share of evidence (%)": st.column_config.NumberColumn(format="%.1f")})
    nodes, edges = set(), []
    for r in rows[:12]:
        p = r["nodes"]
        nodes.update(p)
        edges += [(x, y, kg.rel_text(x, y)) for x, y in zip(p, p[1:])]
    components.html(pyvis_html(kg, nodes, list(set(edges)), height=height, focus=(a, b)), height=height + 20)


# ---------------------------------------------------------------- sidebar
st.sidebar.markdown(f'<div class="brand"><span class="logo">🧬</span><span class="name">{APP_NAME}</span></div>'
                    '<div class="brand-tag">Knowledge-graph drug intelligence</div>', unsafe_allow_html=True)
ICONS = {"Overview": "🏠", "Explore the graph": "🕸️", "Drug repurposing": "💊",
         "Drug–drug interactions": "⚠️", "Model evaluation": "📊", "Method & data": "📘"}
page = st.sidebar.radio("Navigate", list(ICONS), format_func=lambda p: f"{ICONS[p]}  {p}")
st.sidebar.markdown("---")
st.sidebar.caption(f"Graph: {stats['nodes']:,} nodes · {stats['edges']:,} edges · "
                   f"{len(stats['relations'])} relation types")
st.sidebar.caption(f"Scoring model: **{kg.meta['model_ctd']}** (repurposing), "
                   f"**{kg.meta['model_cic']}** (DDI)")
st.sidebar.caption(DISCLAIMER)

# ================================================================ OVERVIEW
if page == "Overview":
    st.markdown(f"""<div class="hero"><div class="eyebrow">🧬 {APP_NAME}</div>
<h1>{APP_TITLE}</h1>
<p>One biomedical knowledge graph linking drugs, diseases, genes, side effects, pathways and symptoms
(Hetionet + DrugBank). Graph-embedding and graph-neural-network models predict <b>new uses for existing
drugs</b> and <b>risky drug combinations</b>, and every prediction comes with the graph evidence behind it.</p>
</div>""", unsafe_allow_html=True)
    c = st.columns(5)
    c[0].metric("Nodes", f"{stats['nodes']:,}")
    c[1].metric("Edges", f"{stats['edges']:,}")
    c[2].metric("Drugs", f"{stats['node_types']['Compound']:,}")
    c[3].metric("Diseases", f"{stats['node_types']['Disease']:,}")
    c[4].metric("Known drug–drug interactions", f"{stats['relations']['CiC (interacts (DDI))']:,}")
    st.image(str(FIG / "schema.png"), use_container_width=True)
    best = metrics.set_index("model")
    b1, b2 = kg.meta["model_ctd"], kg.meta["model_cic"]
    st.subheader("Headline results on held-out test edges")
    c = st.columns(4)
    c[0].metric("Repurposing AUROC", f"{best.loc[b1, 'ctd_AUROC']:.3f}", help=f"model {b1}")
    c[1].metric("Repurposing Hits@10", f"{best.loc[b1, 'ctd_Hits@10']:.1%}",
                help="share of held-out treatments where the true drug is ranked in the top 10 out of 1,541")
    c[2].metric("DDI AUROC", f"{best.loc[b2, 'cic_AUROC']:.3f}", help=f"model {b2}")
    c[3].metric("DDI AUPRC", f"{best.loc[b2, 'cic_AUPRC']:.3f}")
    st.subheader("What you can do")
    cards = [("🕸️", "Explore the graph", "Search any drug, disease or gene and browse its neighbourhood, hubs and communities."),
             ("💊", "Find repurposing candidates", "Rank drugs for a disease (or diseases for a drug) and see the evidence paths."),
             ("⚠️", "Check drug combinations", "Screen a medication list for known and predicted interactions."),
             ("📊", "Inspect the models", "Compare heuristics, KG embeddings, the R-GCN and the hybrid model on held-out data.")]
    for col, (ic, h, b) in zip(st.columns(4), cards):
        col.markdown(f'<div class="card"><div class="ic">{ic}</div><div class="h">{h}</div>'
                     f'<div class="b">{b}</div></div>', unsafe_allow_html=True)

# ================================================================ EXPLORE
elif page == "Explore the graph":
    page_header("🕸️", "Explore the knowledge graph", "Browse entities, hubs, communities and the structure that drives prediction.")
    tab1, tab2, tab3 = st.tabs(["Entity neighbourhood", "Structure & centrality", "Communities"])
    with tab1:
        c1, c2 = st.columns([1, 2])
        kind = c1.selectbox("Entity type", ["Compound", "Disease", "Gene", "Side Effect", "Pathway",
                                            "Pharmacologic Class", "Symptom", "Anatomy"])
        defaults = {"Compound": "Metformin", "Disease": "type 2 diabetes mellitus"}
        nid = node_picker("Entity", kind, "explore_node", defaults.get(kind)) if True else None
        row = kg.nodes.set_index("id").loc[nid]
        with c1:
            st.metric("Degree", f"{row.degree:,}")
            st.metric("PageRank rank", f"#{int((kg.nodes.pagerank > row.pagerank).sum()) + 1:,} / {len(kg.nodes):,}")
            if kind == "Compound":
                st.caption(f"Classes: {kg.drug_classes(nid) or '—'}")
        nb = kg.neighbours(nid)
        with c2:
            counts = nb.groupby(["relation", "type"]).size().reset_index(name="count").sort_values("count")
            fig = go.Figure(go.Bar(x=counts["count"], y=counts.relation + " · " + counts.type, orientation="h",
                                   marker_color=[KIND_COLOR.get(t, "#898781") for t in counts.type],
                                   hovertemplate="%{y}: %{x}<extra></extra>"))
            st.plotly_chart(fig_style(fig, 60 + 26 * len(counts)).update_layout(title="Neighbours by relation"),
                            use_container_width=True)
        show_types = st.multiselect("Neighbour types to draw", sorted(nb.type.unique()),
                                    default=[t for t in ["Disease", "Compound", "Gene"] if t in nb.type.unique()][:2])
        k = st.slider("Max neighbours drawn (highest degree first)", 5, 80, 30)
        sub = nb[nb.type.isin(show_types)].drop_duplicates("id").nlargest(k, "degree")
        components.html(pyvis_html(kg, set(sub.id) | {nid},
                                   [(nid, i, r) for i, r in zip(sub.id, sub.relation)], height=520, focus=(nid,)),
                        height=540)
        with st.expander("All neighbours (table)"):
            st.dataframe(nb.drop(columns="id"), hide_index=True, use_container_width=True)
    with tab2:
        c1, c2 = st.columns(2)
        c1.image(str(FIG / "degree_distribution.png"), use_container_width=True)
        c2.image(str(FIG / "shortest_paths.png"), use_container_width=True)
        st.caption(f"Graph is a single connected component; mean degree {stats['mean_degree']:.1f}, "
                   f"median {stats['median_degree']:.0f} (heavy-tailed). Known drug–disease treatment pairs are "
                   f"on average {stats['shortest_path']['treats_mean']:.2f} hops apart vs "
                   f"{stats['shortest_path']['random_mean']:.2f} for random pairs, which is the signal link prediction exploits.")
        st.image(str(FIG / "pagerank_top.png"), use_container_width=True)
        kind2 = st.selectbox("Top entities by PageRank", sorted(kg.nodes.kind.unique()), index=1)
        st.dataframe(kg.nodes[kg.nodes.kind == kind2].nlargest(25, "pagerank")[["name", "degree", "pagerank"]],
                     hide_index=True, use_container_width=True)
    with tab3:
        dn = stats["drug_network"]
        st.markdown(f"**Drug similarity network** (shared protein targets + chemical similarity): "
                    f"{dn['nodes']:,} drugs, {dn['edges']:,} links → Louvain finds **{dn['communities']} communities** "
                    f"(modularity {dn['modularity']:.2f}). Agreement with pharmacologic classes: "
                    f"NMI = {dn['NMI_vs_pharmacologic_class']:.2f}, so communities rediscover drug mechanisms "
                    "without being told.")
        st.dataframe(pd.read_csv(DATA / "drug_communities_summary.csv"), hide_index=True, use_container_width=True)
        dd = stats["disease_network"]
        st.markdown(f"**Disease network** (shared associated genes, Jaccard ≥ 0.05): {dd['nodes']} diseases → "
                    f"**{dd['communities']} communities** (modularity {dd['modularity']:.2f}).")
        st.dataframe(pd.read_csv(DATA / "disease_communities.csv"), hide_index=True, use_container_width=True)

# ================================================================ REPURPOSING
elif page == "Drug repurposing":
    page_header("💊", "Drug repurposing", "Predict new drug → disease links and inspect the evidence behind each candidate.")
    st.caption(DISCLAIMER)
    mode = st.radio("Search by", ["Disease → candidate drugs", "Drug → candidate diseases"], horizontal=True)
    k = st.slider("Number of candidates", 5, 50, 15)
    if mode.startswith("Disease"):
        d = node_picker("Disease", "Disease", "rep_d", "hypertension")
        s = kg.S_ctd[:, kg.d_pos[d]]
        order = np.argsort(-s)
        rows, known = [], []
        for i in order:
            c = kg.compounds[i]
            sp = kg.ctd_lookup(c, d)
            r = {"drug": kg.name[c], "score percentile": kg.pct_ctd(s[i]), "rank": len(rows) + 1,
                 "classes": kg.drug_classes(c), "id": c}
            if sp in ("train", "valid"):
                known.append(r); continue
            r["status"] = "✅ held-out true treatment (recovered)" if sp == "test" else "🆕 new candidate"
            rows.append(r)
            if len(rows) >= k:
                break
        df = pd.DataFrame(rows)
        n_known = int(((kg.ctd["tail"] == d) & (kg.ctd.split != "test")).sum())
        st.markdown(f"Known treatments used for training are hidden from the ranking "
                    f"({n_known} for this disease). "
                    "Rows marked ✅ are real treatments the model **never saw**, which is direct evidence it works.")
        st.dataframe(df[["rank", "drug", "status", "score percentile", "classes"]], hide_index=True,
                     use_container_width=True,
                     column_config={"score percentile": st.column_config.ProgressColumn(format="%.2f", min_value=90, max_value=100)})
        pick = st.selectbox("Explain a candidate", df.drug.tolist())
        c = df.loc[df.drug == pick, "id"].iloc[0]
        st.subheader(f"Why {pick} for {kg.name[d]}?")
        show_explanation(c, d)
    else:
        c = node_picker("Drug", "Compound", "rep_c", "Metformin")
        s = kg.S_ctd[kg.c_pos[c]]
        order = np.argsort(-s)
        rows = []
        for j in order:
            d = kg.diseases[j]
            sp = kg.ctd_lookup(c, d)
            if sp in ("train", "valid"):
                continue
            rows.append({"rank": len(rows) + 1, "disease": kg.name[d], "score percentile": kg.pct_ctd(s[j]),
                         "status": "✅ held-out true treatment" if sp == "test" else "🆕 new candidate", "id": d})
            if len(rows) >= k:
                break
        df = pd.DataFrame(rows)
        st.caption(f"Classes: {kg.drug_classes(c) or '—'} · current indications in graph: "
                   + (", ".join(kg.name[x] for x in kg.ctd.query("head == @c")["tail"]) or "none"))
        st.dataframe(df[["rank", "disease", "status", "score percentile"]], hide_index=True, use_container_width=True,
                     column_config={"score percentile": st.column_config.ProgressColumn(format="%.2f", min_value=90, max_value=100)})
        pick = st.selectbox("Explain a candidate", df.disease.tolist())
        d = df.loc[df.disease == pick, "id"].iloc[0]
        st.subheader(f"Why {kg.name[c]} for {pick}?")
        show_explanation(c, d)

# ================================================================ DDI
elif page == "Drug–drug interactions":
    page_header("⚠️", "Drug–drug interaction checker", "Screen a medication list for known and predicted interactions.")
    st.caption(DISCLAIMER)
    tab1, tab2 = st.tabs(["Check a medication list", "Predicted partners of one drug"])
    names = kg.nodes[kg.nodes.kind == "Compound"].sort_values("name")
    n2id = dict(zip(names.name, names.id))
    with tab1:
        demo = ["Warfarin", "Acetylsalicylic acid", "Fluconazole", "Simvastatin", "Metformin"]
        sel = st.multiselect("Medications (2–8)", names.name.tolist(),
                             default=[x for x in demo if x in n2id], max_selections=8)
        if len(sel) >= 2:
            rows = []
            for a, b in combinations(sel, 2):
                ia, ib = n2id[a], n2id[b]
                desc, sp = kg.ddi_lookup(ia, ib)
                sc = kg.S_cic[kg.c_pos[ia], kg.c_pos[ib]]
                pct = kg.pct_cic(sc)
                if desc and sp != "test":
                    status = "🔴 Known interaction (DrugBank)"
                elif pct >= 90:
                    status = "🟠 Predicted high risk" + (" — ✅ confirmed by held-out DrugBank record" if sp == "test" else "")
                elif pct >= 75:
                    status = "🟡 Predicted moderate risk"
                else:
                    status = "🟢 No interaction expected"
                rows.append({"drug A": a, "drug B": b, "status": status, "model score percentile": pct,
                             "DrugBank description": desc or "—"})
            df = pd.DataFrame(rows).sort_values("model score percentile", ascending=False)
            st.dataframe(df, hide_index=True, use_container_width=True,
                         column_config={"model score percentile": st.column_config.ProgressColumn(format="%.1f", min_value=0, max_value=100)})
            # interaction graph of the list
            ids = [n2id[x] for x in sel]
            e = [(n2id[r["drug A"]], n2id[r["drug B"]], r["status"][:2]) for r in rows if not r["status"].startswith("🟢")]
            components.html(pyvis_html(kg, ids, e, height=380, focus=ids), height=400)
            pa, pb = st.columns(2)
            a = pa.selectbox("Explain pair: drug A", sel, index=0)
            b = pb.selectbox("drug B", [x for x in sel if x != a], index=0)
            show_explanation(n2id[a], n2id[b], height=420)
    with tab2:
        c = n2id[st.selectbox("Drug", names.name.tolist(), index=names.name.tolist().index("Warfarin"))]
        k = st.slider("Number of predicted partners", 5, 50, 15, key="ddi_k")
        s = kg.S_cic[kg.c_pos[c]].copy()
        s[kg.c_pos[c]] = -np.inf
        rows = []
        for j in np.argsort(-s):
            o = kg.compounds[j]
            desc, sp = kg.ddi_lookup(c, o)
            if desc and sp != "test":
                continue
            rows.append({"rank": len(rows) + 1, "drug": kg.name[o], "score percentile": kg.pct_cic(s[j]),
                         "status": ("✅ held-out DrugBank interaction: " + desc) if sp == "test" else "🆕 not in DrugBank"})
            if len(rows) >= k:
                break
        n_known = sum(1 for (h, t), sp in kg.ddi_split.items() if c in (h, t) and sp != "test")
        st.caption(f"{n_known} interactions already known for {kg.name[c]} are hidden.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                     column_config={"score percentile": st.column_config.ProgressColumn(format="%.2f", min_value=90, max_value=100)})

# ================================================================ EVALUATION
elif page == "Model evaluation":
    page_header("📊", "Model evaluation", "All models scored on edges hidden before training.")
    st.markdown("Edges were split **before** training: 20% of *treats* edges (151) and 10% of DDI edges "
                "(14,238) are hidden as test set, 10% as validation for model selection. Ranking metrics are "
                "**filtered**: other known positives are removed before ranking the true answer among all "
                "1,541 drugs.")
    task = st.radio("Task", ["Drug repurposing (treats)", "Drug–drug interaction"], horizontal=True)
    p = "ctd" if task.startswith("Drug rep") else "cic"
    cols = ["model", "family", f"{p}_AUROC", f"{p}_AUPRC", f"{p}_MRR", f"{p}_Hits@1", f"{p}_Hits@10", f"{p}_Hits@50"]
    tbl = metrics[cols].rename(columns=lambda x: x.replace(f"{p}_", "")).sort_values("MRR", ascending=False)
    st.dataframe(tbl, hide_index=True, use_container_width=True,
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in tbl.columns[2:]})
    c1, c2 = st.columns(2)
    for col, m in [(c1, "MRR"), (c2, "Hits@10")]:
        t = tbl.sort_values(m)
        fig = go.Figure(go.Bar(x=t[m], y=t.model, orientation="h", marker_color=SERIES[0] if p == "ctd" else SERIES[1],
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        col.plotly_chart(fig_style(fig, 330).update_layout(title=f"{m} (test)"), use_container_width=True)
    st.image(str(FIG / f"roc_pr_{p}.png"), use_container_width=True)
    st.image(str(FIG / "training_curves.png"), use_container_width=True)

# ================================================================ METHOD
else:
    page_header("📘", "Method & data", "Sources, pipeline, models and limitations.")
    st.markdown((DATA / "method.md").read_text(encoding="utf-8"))

st.markdown(f'<div class="app-footer">{APP_NAME} · {APP_TITLE}<br>Data: Hetionet v1.0 & DrugBank (via TDC) · Built with PyKEEN, PyTorch Geometric & Streamlit</div>', unsafe_allow_html=True)
