"""Step 5 - Generate the project report (HTML -> PDF) from the actual results."""
import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from kg import KG  # noqa: E402

ART, APP, OUT = ROOT / "artifacts", ROOT / "app" / "data", ROOT / "report"
OUT.mkdir(exist_ok=True)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

# ---- fill these in before submitting (or edit the PDF cover) ----------------
GROUP = ["Vasiliki KARKALOU", "Tanvir CHOWDHURY", "Med Amine BELKOUBAA", "Teddy ANDRIEU"]
PLATFORM_URL = "https://github.com/medaminebk/PharmaNexus"
VIDEO_URL = "https://github.com/medaminebk/PharmaNexus/blob/main/video/PharmaNexus_Demo_EN.mp4"
REPO_URL = "https://github.com/medaminebk/PharmaNexus"
PROJECT_NO = "Project 6 —"
_info = ROOT / "report" / "submission_info.json"   # optional local overrides (not in git)
if _info.exists():
    _d = json.loads(_info.read_text(encoding="utf-8"))
    PROJECT_NO = _d.get("project_number", ""); GROUP = _d.get("group", GROUP); PLATFORM_URL = _d.get("platform_url", PLATFORM_URL); VIDEO_URL = _d.get("video_url", VIDEO_URL)


def img(name, width="100%"):
    p = ART / "figures" / name
    b = base64.b64encode(p.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b}" style="width:{width}">'


def table(df, fmt=None, cls=""):
    fmt = fmt or {}
    h = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = ""
    for _, r in df.iterrows():
        rows += "<tr>" + "".join(
            f"<td>{fmt[c](r[c]) if c in fmt else r[c]}</td>" for c in df.columns) + "</tr>"
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{rows}</tbody></table>'


def main():
    stats = json.loads((ART / "graph_stats.json").read_text())
    m = pd.read_csv(ART / "metrics.csv")
    kg = KG()
    best_ctd, best_cic = kg.meta["model_ctd"], kg.meta["model_cic"]
    mi = m.set_index("model")
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731

    # ---------------- results tables ----------------
    def res_table(p):
        t = m[["model", "family", f"{p}_AUROC", f"{p}_AUPRC", f"{p}_MRR", f"{p}_Hits@1", f"{p}_Hits@10",
               f"{p}_Hits@50"]].copy()
        t.columns = ["Model", "Family", "AUROC", "AUPRC", "MRR", "Hits@1", "Hits@10", "Hits@50"]
        best = {c: t[c].max() for c in t.columns[2:]}
        fm = {c: (lambda c: lambda x: f"<b>{x:.3f}</b>" if np.isclose(x, best[c]) else f"{x:.3f}")(c)
              for c in t.columns[2:]}
        return table(t, fm, "num")

    # ---------------- case studies ----------------
    ctd = kg.ctd
    test = ctd[ctd.split == "test"]
    known = ctd[ctd.split != "test"]
    rec = []
    for h, t in zip(test["head"], test["tail"]):
        col = kg.S_ctd[:, kg.d_pos[t]].copy()
        other = known[known["tail"] == t]["head"].map(kg.c_pos).values
        col[other] = -np.inf
        rank = int((col > col[kg.c_pos[h]]).sum()) + 1
        rec.append({"Disease": kg.name[t], "Held-out drug": kg.name[h], "Rank (of 1,541)": rank,
                    "h": h, "t": t})
    rec = pd.DataFrame(rec).sort_values("Rank (of 1,541)")
    n_top10 = int((rec["Rank (of 1,541)"] <= 10).sum())
    n_top50 = int((rec["Rank (of 1,541)"] <= 50).sum())

    # showcase disease: the one with most held-out treatments
    dshow = test["tail"].value_counts().index[0]
    s = kg.S_ctd[:, kg.d_pos[dshow]]
    rows = []
    for i in np.argsort(-s):
        c = kg.compounds[i]
        sp = kg.ctd_lookup(c, dshow)
        if sp in ("train", "valid"):
            continue
        rows.append({"Rank": len(rows) + 1, "Candidate drug": kg.name[c],
                     "Status": "held-out true treatment ✔" if sp == "test" else "new hypothesis",
                     "Pharmacologic class": kg.drug_classes(c) or "—"})
        if len(rows) == 10:
            break
    show_tbl = pd.DataFrame(rows)

    ex = rec.iloc[0]
    paths, summary, npaths = kg.explain(ex.h, ex.t, top=6)
    ex_paths = "".join(f"<li>{p['path']} <span class='muted'>({p['weight']:.1f}% of evidence)</span></li>"
                       for p in paths)
    ex_sum = table(summary.head(5).rename(columns={"share of evidence (%)": "Evidence share (%)"}),
                   {"Evidence share (%)": lambda x: f"{x:.1f}"})

    ddi = kg.ddi
    dt = ddi[ddi.split == "test"].copy()
    dt["score"] = [kg.S_cic[kg.c_pos[a], kg.c_pos[b]] for a, b in zip(dt["head"], dt["tail"])]
    dt = dt.sort_values("score", ascending=False).head(6)
    ddi_rows = pd.DataFrame({
        "Drug A": [kg.name[a] for a in dt["head"]], "Drug B": [kg.name[b] for b in dt["tail"]],
        "Score percentile": [f"{kg.pct_cic(x):.2f}" for x in dt.score],
        "DrugBank (hidden during training)": [d.replace("#Drug1", kg.name[a]).replace("#Drug2", kg.name[b])
                                              for a, b, d in zip(dt["head"], dt["tail"], dt.description)]})

    rels = pd.DataFrame([(k.split(" (")[0], k[k.index("(") + 1:-1], v)
                         for k, v in stats["relations"].items()], columns=["Code", "Relation", "Edges"])
    nt = pd.DataFrame(list(stats["node_types"].items()), columns=["Node type", "Nodes"])
    comm = pd.read_csv(ART / "drug_communities_summary.csv").head(8)
    comm.columns = ["#", "Size", "Dominant pharmacologic classes", "Most connected drugs"]
    sp = stats["shortest_path"]
    dn, dd = stats["drug_network"], stats["disease_network"]
    rg = json.loads((ART / "metrics_RGCN.json").read_text()) if (ART / "metrics_RGCN.json").exists() else {}
    hyb = json.loads((ART / "metrics_Hybrid.json").read_text())
    MP_NAMES = {"CiPCiCtD": "same pharmacologic class as a treating drug", "CbGbCtD": "shared targets with a treating drug",
                "CtDrD": "treats a similar disease", "CrCtD": "chemically similar to a treating drug",
                "CiCtD": "interacts with a treating drug", "CcSEcCtD": "shared side effects with a treating drug",
                "CbGaD": "binds a disease-associated gene", "CdGuD": "down-regulates genes the disease up-regulates",
                "CrCiC": "chemically similar to an interaction partner", "CiPCiCiC": "same class as an interaction partner",
                "CiCiC": "shares interaction partners", "CbGbC": "shared targets"}

    def top_coefs(task):
        c = {k: v for k, v in hyb[f"coefficients_{task}"].items() if k in MP_NAMES}
        top = sorted(c, key=lambda k: -c[k])[:3]
        return ", ".join(f"<i>{MP_NAMES[k]}</i> ({k}, {c[k]:+.2f})" for k in top)

    kge_best = max(["TransE", "DistMult", "ComplEx", "RotatE"],
                   key=lambda k: mi.loc[k, "ctd_MRR"] if k in mi.index else -1)

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Drug repurposing and drug–drug interactions with knowledge graphs</title>
<style>
@page {{ size: A4; margin: 18mm 16mm 18mm 16mm; }}
body {{ font-family: "Segoe UI", system-ui, sans-serif; color:#0b0b0b; font-size:10.5pt; line-height:1.45; }}
h1 {{ font-size:22pt; margin:0 0 6px; line-height:1.15 }}
h2 {{ font-size:14pt; margin:22px 0 6px; border-bottom:2px solid #2a78d6; padding-bottom:3px; break-after:avoid }}
h3 {{ font-size:11.5pt; margin:14px 0 4px; break-after:avoid }}
p {{ margin:5px 0 8px; text-align:justify }}
.muted {{ color:#52514e }} .small {{ font-size:9pt }}
table {{ border-collapse:collapse; width:100%; margin:6px 0 10px; font-size:9pt; break-inside:avoid }}
th {{ text-align:left; background:#f0efec; padding:4px 6px; border-bottom:1px solid #c3c2b7 }}
td {{ padding:3px 6px; border-bottom:1px solid #e1e0d9; vertical-align:top }}
table.num td:nth-child(n+3) {{ text-align:right; font-variant-numeric: tabular-nums }}
figure {{ margin:8px 0 12px; break-inside:avoid }} figcaption {{ font-size:9pt; color:#52514e; margin-top:2px }}
.cover {{ page-break-after:always; padding-top:40mm }}
.kv td:first-child {{ width:30%; font-weight:600; background:#f0efec }}
.box {{ background:#f3f7fd; border-left:4px solid #2a78d6; padding:8px 12px; margin:10px 0; break-inside:avoid }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:10px }}
code {{ font-family: Consolas, monospace; font-size:9pt; background:#f0efec; padding:0 3px }}
ul {{ margin:4px 0 8px 18px; padding:0 }} li {{ margin:2px 0 }}
.pb {{ page-break-before:always }}
</style></head><body>

<div class="cover">
<div class="muted">M2 SIA · Graph Mining · Université de Bourgogne · Group project</div>
<h1>Drug repurposing and drug–drug interactions with knowledge graphs</h1>
<p style="font-size:13pt" class="muted">PharmaNexus: knowledge-graph embeddings, graph neural networks and explainable link prediction on Hetionet + DrugBank</p>
<table class="kv" style="margin-top:30px">
<tr><td>Group members</td><td>{"<br>".join(GROUP)}</td></tr>
<tr><td>Project</td><td>Drug repurposing and drug–drug interactions with knowledge graphs</td></tr>
<tr><td>Platform link</td><td>{PLATFORM_URL}</td></tr>
<tr><td>Video link</td><td>{VIDEO_URL}</td></tr>
<tr><td>Code repository</td><td>{REPO_URL}</td></tr>
<tr><td>Supervisor</td><td>Cheikh Brahim EL VAIGH</td></tr>
</table>
<div class="box" style="margin-top:30px"><b>Summary.</b> We merged <b>Hetionet</b> with <b>DrugBank drug–drug interactions</b> into a
knowledge graph of <b>{stats['nodes']:,} nodes</b> (8 types) and <b>{stats['edges']:,} edges</b> (17 relation types), explored it
(degrees, PageRank, Louvain communities, paths) and compared <b>{len(m)} link-prediction approaches</b>: graph heuristics, three PyKEEN
knowledge-graph embeddings (TransE, DistMult, RotatE), an R-GCN graph neural network, a <b>hybrid model</b> that learns how much each
biological metapath and each model matters, and an ensemble. On edges hidden
before training, the selected repurposing model (<b>{best_ctd}</b>) reaches AUROC <b>{mi.loc[best_ctd, 'ctd_AUROC']:.3f}</b> and
ranks the true drug in the top 10 of 1,541 drugs for <b>{pct(mi.loc[best_ctd, 'ctd_Hits@10'])}</b> of held-out treatments. The DDI
model (<b>{best_cic}</b>) reaches AUROC <b>{mi.loc[best_cic, 'cic_AUROC']:.3f}</b>. Every prediction is explained by the graph paths that
connect the two entities, inside an online Streamlit application.</div>
</div>

<h2>1. Problem and objectives</h2>
<p>Developing a new drug takes 10–15 years and more than a billion euros. <b>Drug repurposing</b> finds new indications for already approved
drugs, whose safety is known, which shortens this path dramatically. Conversely, patients increasingly take several drugs at once, and
<b>drug–drug interactions (DDIs)</b> are a major cause of adverse events. Both questions can be phrased as <b>missing links</b> in a biomedical
knowledge graph (KG): a missing <code>Compound –treats→ Disease</code> edge is a repurposing hypothesis, and a missing
<code>Compound –interacts– Compound</code> edge is a potential dangerous combination.</p>
<p>Following the project brief, we (i) load a biomedical KG with drugs, diseases, genes and side effects and explore it (degrees, paths,
communities); (ii) train knowledge-graph embeddings (TransE, RotatE, …) and a GNN (R-GCN) to predict missing drug–disease and drug–drug links;
(iii) explain each prediction with the paths that connect the drug to the disease; and (iv) let users search any drug or disease in an online app.</p>

<h2>2. Data</h2>
<h3>2.1 Choice of dataset</h3>
<p>The brief suggests four sources. We compared them on what the project needs: named, interpretable entities (for the app and the
explanations), both target relations (<i>treats</i> and <i>interacts</i>), mechanistic context (genes, side effects), and a size that fits a
free cloud host.</p>
{table(pd.DataFrame([
        ["PrimeKG", "17k diseases, 8M edges, drug–drug edges", "Very large (≈1 GB); too heavy for free hosting; drug–drug edges without interaction type"],
        ["<b>Hetionet</b>", "47k nodes, 2.25M edges, 24 relations, curated <i>treats</i> edges (Project Rephetio)", "<b>Built for drug repurposing</b>, readable names, DrugBank IDs, compact; no DDI edges"],
        ["OGB ogbl-ddi / ogbl-biokg", "Benchmark graphs", "Anonymised node IDs: no names, so no explanations and no searchable app"],
        ["<b>TDC DrugBank DDI</b>", "191,808 DDIs, 86 interaction types with text", "<b>Real interaction descriptions</b>, uses DrugBank IDs, so it merges directly with Hetionet"],
    ], columns=["Dataset", "Content", "Assessment"]))}
<p><b>Decision: Hetionet v1.0 + DrugBank DDI from TDC.</b> Hetionet gives the repurposing relation and the biological context.
TDC adds the drug–drug interactions with human-readable descriptions (e.g. <i>"Warfarin may increase the anticoagulant activities of
Acetylsalicylic acid"</i>). Both identify drugs by DrugBank ID, so the merge is exact: {stats['relations']['CiC (interacts (DDI))']:,} interactions fall
between Hetionet drugs.</p>

<h3>2.2 Graph construction</h3>
<p>We keep every Hetionet relation that touches a drug or a disease, plus gene–gene interactions and gene–pathway membership, which provide
the mechanistic bridge between drugs and diseases. Gene–biological-process and anatomy–gene expression edges (1.3M edges of generic signal) are
dropped so the graph fits in the memory of a free host. DDIs are made undirected and de-duplicated. The result is a single connected
component (<code>src/prepare_data.py</code>).</p>
<div class="grid2"><div>{table(nt, {"Nodes": lambda x: f"{x:,}"})}</div>
<div>{table(rels.sort_values("Edges", ascending=False), {"Edges": lambda x: f"{x:,}"})}</div></div>
<figure>{img("schema.png")}<figcaption>Figure 1. Schema of the knowledge graph. The two target relations are drawn in blue.</figcaption></figure>

<h2 class="pb">3. Graph exploration</h2>
<h3>3.1 Degrees and hubs</h3>
<p>The graph has {stats['nodes']:,} nodes and {stats['edges']:,} edges (density {stats['density']:.4f}). The mean degree is {stats['mean_degree']:.1f}
but the median is only {stats['median_degree']:.0f}: the degree distribution is heavy-tailed (Figure 2). Drugs (mean degree
{stats['mean_degree_by_type']['Compound']:.0f}) and diseases ({stats['mean_degree_by_type']['Disease']:.0f}) are by far the most connected types, while genes
average {stats['mean_degree_by_type']['Gene']:.0f}. PageRank on the whole graph (Figure 3) highlights broadly-acting drugs such as kinase inhibitors, anthracyclines
and immunosuppressants, and multi-factorial diseases (cancers, schizophrenia, polycystic ovary syndrome).</p>
<div class="grid2"><figure>{img("degree_distribution.png")}<figcaption>Figure 2. Complementary cumulative degree distribution per node type (log–log).</figcaption></figure>
<figure>{img("shortest_paths.png")}<figcaption>Figure 4. Shortest-path length between drug–disease pairs after removing all <i>treats</i> edges.</figcaption></figure></div>
<figure>{img("pagerank_top.png")}<figcaption>Figure 3. Top drugs and diseases by PageRank (damping 0.85).</figcaption></figure>

<h3>3.2 Paths: the signal behind link prediction</h3>
<p>After deleting every <i>treats</i> edge, a known drug–disease treatment pair is on average <b>{sp['treats_mean']:.2f} hops</b> apart, against
<b>{sp['random_mean']:.2f}</b> for random drug–disease pairs. {100 * sp['treats_dist'].get('2', 0) / sum(sp['treats_dist'].values()):.0f}% of treatment pairs are linked by a
2-hop path (e.g. drug → target gene ← disease-associated gene, or drug → similar drug → disease), against
{100 * sp['random_dist'].get('2', 0) / sum(sp['random_dist'].values()):.0f}% of random pairs (Figure 4). This locality is what both the path heuristics and the learned
models exploit, and it is also how we explain predictions.</p>

<h3>3.3 Communities</h3>
<p>We built a <b>drug similarity network</b> (two drugs are linked if they share at least 2 protein targets or are chemically similar) with
{dn['nodes']:,} drugs and {dn['edges']:,} links, and ran <b>Louvain</b> community detection. It finds <b>{dn['communities']} communities</b>
(modularity {dn['modularity']:.2f}). Although Louvain never sees the pharmacologic classes, its communities agree with them
(normalised mutual information <b>{dn['NMI_vs_pharmacologic_class']:.2f}</b>): the graph structure recovers drug mechanisms (Table 3). On a
<b>disease network</b> (shared associated genes, Jaccard ≥ 0.05) Louvain finds {dd['communities']} disease communities (modularity {dd['modularity']:.2f}),
which group cancers, autoimmune/inflammatory diseases, neuro-psychiatric disorders and metabolic diseases.</p>
{table(comm)}
<p class="small muted">Table 3. Largest drug communities, with their dominant pharmacologic classes and most connected members.</p>

<h2 class="pb">4. Methods</h2>
<h3>4.1 Tasks and leakage-free splits</h3>
<p><b>Task A (repurposing)</b>: predict <code>Compound –treats→ Disease</code>. Its 755 edges are split 70/10/20 (529 train, 75 validation, 151 test);
we use a larger test share because the relation is small. <b>Task B (DDI)</b>: predict <code>Compound –interacts– Compound</code>. Its
{stats['relations']['CiC (interacts (DDI))']:,} edges are split 80/10/10 (14,238 test edges). Validation and test edges are <b>removed from the graph before any
training</b>, including from the message-passing graph of the GNN. All models are trained on the same 579,732 training triples.</p>
<h3>4.2 Models</h3>
<ul>
<li><b>Preferential attachment</b> (sanity baseline): score = degree(drug) × degree(disease). It measures how much "popular drugs treat popular diseases" explains.</li>
<li><b>Metapath heuristic (DWPC-style)</b>, after Himmelstein et al. 2017: degree-damped path counts <code>D<sub>r</sub><sup>-0.5</sup> A D<sub>c</sub><sup>-0.5</sup></code> along five
metapaths (C-resembles-C-treats-D, C-binds-G-associates-D, C-treats-D-resembles-D, C-causes-SE-causes⁻¹-C-treats-D, C-inClass-PC-inClass⁻¹-C-treats-D),
rank-averaged. For DDI: Adamic–Adar on the interaction graph + shared targets + structural similarity.</li>
<li><b>Knowledge-graph embeddings (PyKEEN)</b>. Each entity and relation gets a vector, and a triple (h, r, t) is scored by
<b>TransE</b> −‖h + r − t‖ (translation), <b>DistMult</b> ⟨h, r, t⟩ (bilinear, symmetric) or
<b>RotatE</b> −‖h ∘ r − t‖ with |r<sub>i</sub>| = 1 (rotation in complex space). Dimension 128, Adam (lr 3·10⁻³), batch 8,192, 8 negatives per positive
(sLCWA), 60 epochs; the 529 <i>treats</i> triples are oversampled ×20 so the rare target relation is learned; the epoch is selected on validation MRR.</li>
<li><b>R-GCN (PyTorch Geometric)</b>: learnable node embeddings (64-d) → 2 relational graph-convolution layers over 34 relation types (17 + inverses,
basis decomposition with 8 bases, residual connection) → DistMult decoder. At each epoch half of the <i>treats</i> edges and samples of the other relations are
<b>removed from message passing and used as supervision</b> (no label leakage), with type-constrained negatives (a corrupted disease is always a disease).
Binary cross-entropy, Adam (lr 0.01), 300 full-graph epochs.</li>
<li><b>Hybrid (learned stacking, Rephetio-style)</b>: the DWPC of 11 drug→disease metapaths (e.g. C-binds-G-associates-D, C-inClass-PC-inClass⁻¹-C-treats-D,
C-interacts-C-treats-D) and 9 drug–drug metapaths, computed on the <b>training graph</b>, plus node popularity and the scores of the four trained models
(rank-normalised), are combined by a <b>logistic regression</b>. It is fitted on the validation pairs, which the embeddings never saw, against 20 random unknown
pairs per positive. Its validation scores are <b>cross-fitted</b> (5 folds: fit on 4/5, rank the remaining 1/5), so model selection stays fair; the test set is never used.</li>
<li><b>Ensemble</b>: rank-average of the three best models on validation for each task (the hybrid is excluded, since it already stacks the other models).</li>
</ul>
<h3>4.3 Evaluation protocol</h3>
<p><b>Filtered ranking</b>: for each held-out (drug, disease) pair, all 1,541 drugs are scored for that disease. Other known treatments are removed and we
record the rank of the true drug, giving MRR, Hits@1/10/50. For DDI both partners are ranked. <b>AUROC/AUPRC</b>: for repurposing over <i>every</i>
unknown drug–disease pair (≈210k candidates, {pct(m['ctd_AUPRC_random'].iloc[0])} positives, so AUPRC is very demanding); for DDI against an equal number
of drug pairs never reported in DrugBank. Model choice uses <b>validation</b> MRR only; test numbers are reported once.</p>

<h2 class="pb">5. Results</h2>
<h3>5.1 Drug repurposing (Compound–treats–Disease)</h3>
{res_table("ctd")}
<p class="small muted">Table 4. Test results, 151 held-out treatment edges, ranking among 1,541 drugs. Best value per column in bold.</p>
<figure>{img("roc_pr_ctd.png")}<figcaption>Figure 5. ROC and precision–recall curves on the repurposing test set.</figcaption></figure>
<h3>5.2 Drug–drug interactions</h3>
{res_table("cic")}
<p class="small muted">Table 5. Test results, 14,238 held-out DDIs.</p>
<figure>{img("roc_pr_cic.png")}<figcaption>Figure 6. ROC and precision–recall curves on the DDI test set.</figcaption></figure>
<figure>{img("training_curves.png")}<figcaption>Figure 7. Validation MRR during training (used for model selection).</figcaption></figure>

<h3>5.3 Discussion</h3>
<p><b>Popularity is not enough.</b> Preferential attachment already reaches a high AUROC
({mi.loc['Pref. attachment', 'ctd_AUROC']:.3f}), because well-studied drugs treat many diseases. That is why we report ranking metrics and AUPRC, where it
collapses (AUPRC {mi.loc['Pref. attachment', 'ctd_AUPRC']:.3f}). The ensemble multiplies the repurposing AUPRC by
{mi.loc['Ensemble', 'ctd_AUPRC'] / mi.loc['Pref. attachment', 'ctd_AUPRC']:.0f}×.</p>
<p><b>Repurposing: explicit paths and RotatE.</b> The <i>treats</i> relation is tiny (529 training edges). The degree-damped metapath heuristic, which
directly counts biologically meaningful paths (similar drugs, shared targets, similar diseases), is therefore a strong baseline
(MRR {mi.loc['Metapath heuristic', 'ctd_MRR']:.3f}). Among learned models, <b>RotatE</b> is clearly the best embedding (MRR {mi.loc['RotatE', 'ctd_MRR']:.3f},
Hits@10 {pct(mi.loc['RotatE', 'ctd_Hits@10'])}). Its rotations model asymmetric relations such as <i>treats</i> and compositions such as
<i>resembles ∘ treats</i>. TransE is weaker, and <b>DistMult fails</b> (MRR {mi.loc['DistMult', 'ctd_MRR']:.3f}): its scoring function is symmetric, so it cannot
tell <i>drug treats disease</i> from the reverse, and its validation MRR stays low and unstable throughout training (Figure 7). The R-GCN
(MRR {mi.loc['RGCN', 'ctd_MRR']:.3f}) is limited by the same DistMult decoder on this small relation.</p>
<p><b>DDI: the GNN wins.</b> With more than 100k training interactions, learned models dominate the heuristics. The <b>R-GCN</b> obtains the best
single-model AUROC ({mi.loc['RGCN', 'cic_AUROC']:.3f}) and AUPRC ({mi.loc['RGCN', 'cic_AUPRC']:.3f}), against {mi.loc['Metapath heuristic', 'cic_AUROC']:.3f}
for Adamic–Adar-based paths. Message passing aggregates a drug's targets, side effects and existing interaction partners into one representation,
which is exactly the information that predicts interactions. Here the symmetric DistMult decoder suits the symmetric relation.</p>
<p><b>Learning the weights of the paths pays off.</b> The hybrid model gives the best ranking on both tasks: for repurposing MRR
{mi.loc['Hybrid', 'ctd_MRR']:.3f} and Hits@10 {pct(mi.loc['Hybrid', 'ctd_Hits@10'])} (against {mi.loc['Metapath heuristic', 'ctd_MRR']:.3f} for the hand-weighted
metapath heuristic and {mi.loc['RotatE', 'ctd_MRR']:.3f} for RotatE); for DDI MRR {mi.loc['Hybrid', 'cic_MRR']:.3f}, AUROC {mi.loc['Hybrid', 'cic_AUROC']:.3f} and
AUPRC {mi.loc['Hybrid', 'cic_AUPRC']:.3f}, the best values of the benchmark. Its standardised coefficients are interpretable. For repurposing the strongest
mechanistic signals are {top_coefs('ctd')}; for DDI, {top_coefs('cic')}. In other words, a drug is a good candidate when drugs of the same pharmacologic class,
or drugs sharing its targets, already treat the disease, which is the reasoning a pharmacologist would follow.</p>
<p><b>The ensemble remains competitive.</b> Rank-averaging the three best models on validation (repurposing: {", ".join(json.loads((ART / "metrics_Ensemble.json").read_text())["members_ctd"])};
DDI: {", ".join(json.loads((ART / "metrics_Ensemble.json").read_text())["members_cic"])}) gives the best repurposing AUPRC ({mi.loc['Ensemble', 'ctd_AUPRC']:.3f}) and
an MRR of {mi.loc['Ensemble', 'ctd_MRR']:.3f}. With only 75 validation and 151 test treatment edges, the gap between the hybrid and the ensemble on repurposing is
within noise. The online tool uses, for each task, the model with the best validation MRR: <b>{best_ctd}</b> for repurposing and <b>{best_cic}</b> for DDI.</p>

<h2 class="pb">6. Case studies and explanations</h2>
<h3>6.1 Held-out treatments recovered</h3>
<p>With the selected model, <b>{n_top10} of the 151</b> hidden treatments are ranked in the top 10 of 1,541 drugs and {n_top50} in the top 50. The best-recovered pairs:</p>
{table(rec.head(10)[["Disease", "Held-out drug", "Rank (of 1,541)"]])}
<h3>6.2 Ranking for one disease: {kg.name[dshow]}</h3>
<p>Top-10 candidates for <b>{kg.name[dshow]}</b> after hiding its known (training) treatments. "Held-out true treatment" rows are real indications the
model never saw; the others are new hypotheses to be checked in the literature or in trials.</p>
{table(show_tbl)}
<h3>6.3 Explaining a prediction: {ex['Held-out drug']} → {ex['Disease']}</h3>
<p>{npaths:,} paths of length 2–3 connect the two nodes. Each path is weighted by the product of the inverse square-root degrees of its intermediate
nodes, so a specific link (a rare shared target) outweighs a generic one (a hub gene). The strongest evidence paths:</p>
<ul>{ex_paths}</ul>
{ex_sum}
<h3>6.4 Drug–drug interactions recovered</h3>
<p>The held-out DDIs with the highest model scores, with the DrugBank description that was hidden during training:</p>
{table(ddi_rows)}

<h2 class="pb">7. The online platform</h2>
<p>The tool is a <b>Streamlit</b> application (<code>app/streamlit_app.py</code>) that loads only light, precomputed artefacts (graph, score matrices,
metrics: about 10 MB). It needs no GPU or deep-learning library online and starts in a few seconds on Streamlit Community Cloud.</p>
<ul>
<li><b>Overview</b>: graph statistics, schema and headline results.</li>
<li><b>Explore the graph</b>: search any of the {stats['nodes']:,} entities, see its neighbours by relation and an interactive network (pyvis); degree
distributions, PageRank rankings, drug and disease communities.</li>
<li><b>Drug repurposing</b>: choose a disease to rank candidate drugs (or a drug to rank candidate diseases). Known treatments are hidden, recovered held-out
treatments are flagged ✅, and any candidate can be explained with its evidence paths, metapath summary and interactive path graph.</li>
<li><b>Drug–drug interactions</b>: enter a medication list (2–8 drugs) and get every pair labelled as known interaction (with DrugBank text), predicted
high/moderate risk, or no expected interaction, plus an interaction graph and path explanation. Or list the top predicted new partners of a drug.</li>
<li><b>Model evaluation</b>: full benchmark tables, ROC/PR curves and training curves.</li>
<li><b>Method &amp; data</b>: documentation and limitations.</li>
</ul>
<p>Deployment: push the repository to GitHub and create an app on <i>share.streamlit.io</i> with main file <code>app/streamlit_app.py</code> (see README).</p>

<h2>8. Limitations and future work</h2>
<ul>
<li>Hetionet's <i>treats</i> relation covers 136 diseases and 1,541 drugs (2016–2017 snapshot). A larger graph such as PrimeKG would widen coverage at higher compute cost.</li>
<li>A DrugBank pair without a recorded interaction is <i>unknown</i>, not <i>safe</i>, so DDI negatives are noisy and AUROC is optimistic.</li>
<li>The models are transductive: a brand-new drug needs features (e.g. molecular graphs with a GNN on SMILES) to be scored.</li>
<li>Future work: predict the 86 DDI <i>types</i> (multi-class), hyper-parameter search, time-split evaluation, and LLM-generated natural-language summaries of the explanation paths with literature retrieval.</li>
</ul>

<h2>9. Conclusion</h2>
<p>We built a complete, reproducible and online system for drug repurposing and drug–drug interaction prediction: data integration
(Hetionet + DrugBank), graph mining (degree analysis, PageRank, Louvain communities, paths), a benchmark of eight link-prediction approaches (including a learned hybrid model and an ensemble)
spanning heuristics, PyKEEN embeddings and an R-GCN, and explainable predictions in an interactive web interface. The results show that biomedical
knowledge graphs hold enough structure to rediscover hidden treatments and interactions, and the path explanations make each hypothesis
inspectable by a domain expert.</p>

<h2>References</h2>
<ol class="small">
<li>Himmelstein D.S. et al. Systematic integration of biomedical knowledge prioritizes drugs for repurposing. <i>eLife</i> 6:e26726, 2017 (Hetionet).</li>
<li>Huang K. et al. Therapeutics Data Commons. NeurIPS Datasets and Benchmarks, 2021. Wishart D.S. et al. DrugBank 5.0. <i>Nucleic Acids Res.</i> 2018.</li>
<li>Bordes A. et al. Translating embeddings for modeling multi-relational data (TransE). NeurIPS 2013.</li>
<li>Yang B. et al. Embedding entities and relations for learning and inference in knowledge bases (DistMult). ICLR 2015.</li>

<li>Sun Z. et al. RotatE: knowledge graph embedding by relational rotation in complex space. ICLR 2019.</li>
<li>Schlichtkrull M. et al. Modeling relational data with graph convolutional networks (R-GCN). ESWC 2018.</li>
<li>Ali M. et al. PyKEEN 1.0: a Python library for training and evaluating knowledge graph embeddings. <i>JMLR</i> 2021.</li>
<li>Fey M., Lenssen J.E. Fast graph representation learning with PyTorch Geometric. ICLR Workshop 2019.</li>
<li>Blondel V.D. et al. Fast unfolding of communities in large networks (Louvain). <i>J. Stat. Mech.</i> 2008.</li>
<li>Chandak P., Huang K., Zitnik M. Building a knowledge graph to enable precision medicine (PrimeKG). <i>Scientific Data</i> 2023.</li>
</ol>
<p class="small muted">Code: <code>src/</code> (pipeline) and <code>app/</code> (platform). AI assistants were used to help write code and text, as encouraged by the project brief.</p>
</body></html>"""
    (OUT / "report.html").write_text(html, encoding="utf-8")
    from html_to_docx import convert
    convert(html, OUT / "DrugRepurposing_KG_Report.docx")
    print("written", OUT / "DrugRepurposing_KG_Report.docx")
    pdf = OUT / "DrugRepurposing_KG_Report.pdf"
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", (OUT / "report.html").as_uri()], check=True)
    print("written", pdf, pdf.stat().st_size // 1024, "KB")

    # one-page submission sheet requested by the brief
    sub = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size:A4; margin:25mm }} body {{ font-family:"Segoe UI",sans-serif; color:#0b0b0b; font-size:12pt }}
h1 {{ font-size:18pt }} table {{ border-collapse:collapse; width:100% }}
td {{ padding:10px; border-bottom:1px solid #e1e0d9; vertical-align:top }} td:first-child {{ font-weight:600; width:28%; background:#f0efec }}
</style></head><body>
<div style="color:#52514e">M2 SIA · Graph Mining · Université de Bourgogne</div>
<h1>Health care analysis with graphs and AI: group submission</h1>
<table>
<tr><td>Names</td><td>{"<br>".join(GROUP)}</td></tr>
<tr><td>Project</td><td><b>{PROJECT_NO}</b> Drug repurposing and drug–drug interactions with knowledge graphs</td></tr>
<tr><td>Platform link</td><td>{PLATFORM_URL}</td></tr>
<tr><td>Video link</td><td>{VIDEO_URL}</td></tr>
<tr><td>Code repository</td><td>{REPO_URL}</td></tr>
<tr><td>Data</td><td>Hetionet v1.0 + DrugBank drug–drug interactions (TDC): {stats['nodes']:,} nodes, {stats['edges']:,} edges</td></tr>
<tr><td>Methods</td><td>Graph exploration (degrees, PageRank, Louvain, paths); link prediction with metapath heuristics,
PyKEEN embeddings (TransE, DistMult, RotatE), R-GCN (PyTorch Geometric), a hybrid metapath + model stacking (logistic regression) and an ensemble; path-based explanations</td></tr>
<tr><td>Main results (test)</td><td>Repurposing ({best_ctd}): AUROC {mi.loc[best_ctd, 'ctd_AUROC']:.3f}, Hits@10 {pct(mi.loc[best_ctd, 'ctd_Hits@10'])}<br>
DDI ({best_cic}): AUROC {mi.loc[best_cic, 'cic_AUROC']:.3f}, AUPRC {mi.loc[best_cic, 'cic_AUPRC']:.3f}</td></tr>
</table></body></html>"""
    (OUT / "submission.html").write_text(sub, encoding="utf-8")
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT / 'Submission.pdf'}", (OUT / "submission.html").as_uri()], check=True)


if __name__ == "__main__":
    main()
