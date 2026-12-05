"""Step 4 - Compare all models, build a rank-average ensemble, draw the
evaluation figures and export everything the Streamlit app needs."""
import json
import shutil

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import precision_recall_curve, roc_curve

from common import ART, PROC, ROOT, _ddi_negatives, cic_pairs, ctd_pairs, load, report
from style import INK2, SERIES, plt

FIG = ART / "figures"
APP = ROOT / "app" / "data"
FAMILY = {"pref_attach": "Heuristic", "metapath": "Heuristic (DWPC-style)", "TransE": "KG embedding",
          "DistMult": "KG embedding", "ComplEx": "KG embedding", "RotatE": "KG embedding",
          "RGCN": "GNN (R-GCN)", "Hybrid": "Hybrid (learned metapaths + models)",
          "Ensemble": "Ensemble"}
LABEL = {"pref_attach": "Pref. attachment", "metapath": "Metapath heuristic"}


def rn(S):
    return rankdata(S.ravel()).reshape(S.shape) / S.size


def main():
    data = load()
    models = [m for m in ["pref_attach", "metapath", "TransE", "DistMult", "ComplEx", "RotatE", "RGCN", "Hybrid"]
              if (ART / f"metrics_{m}.json").exists()]
    res = {m: json.loads((ART / f"metrics_{m}.json").read_text()) for m in models}
    S = {m: (np.load(ART / f"scores_{m}_ctd.npy"), np.load(ART / f"scores_{m}_cic.npy")) for m in models}

    # ---- ensemble: rank-average of the 3 best learned/heuristic models (by validation MRR)
    # Hybrid is excluded: it already stacks the other models and was fitted on validation pairs
    learned = [m for m in models if m not in ("pref_attach", "Hybrid")]
    top_ctd = sorted(learned, key=lambda m: -res[m]["ctd_valid"]["MRR"])[:3]
    top_cic = sorted(learned, key=lambda m: -res[m]["cic_valid"]["MRR"])[:3]
    E_ctd = np.mean([rn(S[m][0]) for m in top_ctd], 0)
    E_cic = np.mean([rn(S[m][1]) for m in top_cic], 0)
    res["Ensemble"] = report("Ensemble", E_ctd, E_cic, data,
                             extra={"members_ctd": top_ctd, "members_cic": top_cic})
    S["Ensemble"] = (E_ctd, E_cic)
    models.append("Ensemble")

    rows = []
    for m in models:
        r = {"model": LABEL.get(m, m), "key": m, "family": FAMILY[m]}
        for task in ["ctd", "cic"]:
            for k, v in res[m][f"{task}_test"].items():
                r[f"{task}_{k}"] = v
            r[f"{task}_valid_MRR"] = res[m][f"{task}_valid"]["MRR"]
        rows.append(r)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(ART / "metrics.csv", index=False)
    print(tbl[["model", "ctd_MRR", "ctd_Hits@10", "ctd_AUROC", "ctd_AUPRC", "cic_MRR", "cic_Hits@10",
               "cic_AUROC", "cic_AUPRC"]].round(3).to_string(index=False))

    # final model per task = best validation MRR (ensemble included)
    best_ctd = max(models, key=lambda m: res[m]["ctd_valid"]["MRR"])
    best_cic = max(models, key=lambda m: res[m]["cic_valid"]["MRR"])
    print("selected:", best_ctd, best_cic)

    # ---- ROC / PR curves -------------------------------------------------
    show = [m for m in ["pref_attach", "metapath", "RotatE", "RGCN", "Hybrid", "Ensemble"] if m in models]
    # (best KGE in place of RotatE if another one is better)
    kges = [m for m in ["TransE", "DistMult", "ComplEx", "RotatE"] if m in models]
    for task in ["ctd", "cic"]:
        if kges:
            bk = max(kges, key=lambda m: res[m][f"{task}_valid"]["MRR"])
            show_t = [m if m != "RotatE" else bk for m in show]
        else:
            show_t = show
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for i, m in enumerate(show_t):
            M = S[m][0 if task == "ctd" else 1]
            y, s = labels_scores(data, M, task)
            fpr, tpr, _ = roc_curve(y, s)
            pr, rc, _ = precision_recall_curve(y, s)
            lab = f"{LABEL.get(m, m)}"
            axes[0].plot(fpr, tpr, color=SERIES[i], label=f"{lab} ({res[m][f'{task}_test']['AUROC']:.3f})")
            axes[1].plot(rc, pr, color=SERIES[i], label=f"{lab} ({res[m][f'{task}_test']['AUPRC']:.3f})")
        axes[0].plot([0, 1], [0, 1], color="#c3c2b7", lw=1, ls="--")
        axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (AUROC)")
        axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve (AUPRC)")
        for ax in axes:
            ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "upper right")
        fig.suptitle("Drug repurposing (treats) — test set" if task == "ctd" else
                     "Drug–drug interactions — test set", x=0.01, ha="left", fontweight="bold", color="#0b0b0b")
        fig.tight_layout(); fig.savefig(FIG / f"roc_pr_{task}.png"); plt.close(fig)

    # ---- metric comparison bars -----------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, task, col, title in [(axes[0], "ctd", SERIES[0], "Drug repurposing"),
                                 (axes[1], "cic", SERIES[1], "Drug–drug interactions")]:
        t = tbl.sort_values(f"{task}_Hits@10")
        ax.barh(t.model, t[f"{task}_Hits@10"], color=col, height=0.65)
        for y, v in enumerate(t[f"{task}_Hits@10"]):
            ax.text(v + 0.005, y, f"{v:.2f}", va="center", fontsize=8, color=INK2)
        ax.set_title(f"{title}: Hits@10 (test)"); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, t[f"{task}_Hits@10"].max() * 1.18)
    fig.tight_layout(); fig.savefig(FIG / "hits10_comparison.png"); plt.close(fig)

    # ---- training curves -------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, m in enumerate([m for m in ["TransE", "DistMult", "ComplEx", "RotatE", "RGCN"] if m in models]):
        h = pd.DataFrame(res[m]["history"])
        for ax, k in [(axes[0], "ctd_valid_MRR"), (axes[1], "cic_valid_MRR")]:
            ax.plot(h.epoch, h[k], color=SERIES[i], label=m, marker="o", ms=3)
    axes[0].set(title="Validation MRR — repurposing", xlabel="Epoch", ylabel="MRR")
    axes[1].set(title="Validation MRR — DDI", xlabel="Epoch", ylabel="MRR")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "training_curves.png"); plt.close(fig)

    export_app(data, S[best_ctd][0], S[best_cic][1], LABEL.get(best_ctd, best_ctd), LABEL.get(best_cic, best_cic),
               tbl, res)


def labels_scores(data, M, task):
    if task == "ctd":
        known = np.zeros(M.shape, bool)
        for df in [data.train[data.train.relation == "CtD"], data.splits["ctd_valid"]]:
            r, c = ctd_pairs(data, df); known[r, c] = True
        r, c = ctd_pairs(data, data.splits["ctd_test"])
        pos = np.zeros(M.shape, bool); pos[r, c] = True
        return pos[~known], M[~known]
    r, c = cic_pairs(data, data.splits["cic_test"])
    nr, nc = _ddi_negatives(data, len(r), seed=0)
    return np.r_[np.ones(len(r)), np.zeros(len(nr))], np.r_[M[r, c], M[nr, nc]]


def export_app(data, S_ctd, S_cic, m_ctd, m_cic, tbl, res):
    APP.mkdir(parents=True, exist_ok=True)
    (APP / "figures").mkdir(exist_ok=True)
    nodes = data.nodes.merge(pd.read_parquet(ART / "node_centrality.parquet"), on="id")
    nodes[["id", "name", "kind", "degree", "pagerank"]].to_parquet(APP / "nodes.parquet", index=False)
    edges = pd.read_parquet(PROC / "edges.parquet")
    for c in ["head", "relation", "tail"]:
        edges[c] = edges[c].astype("category")
    edges.to_parquet(APP / "edges.parquet", index=False)

    def tagged(rel, keys):
        parts = [data.train[data.train.relation == rel].assign(split="train")]
        parts += [data.splits[f"{keys}_{s}"].assign(split=s) for s in ["valid", "test"]]
        return pd.concat(parts)[["head", "tail", "split"]]

    tagged("CtD", "ctd").to_parquet(APP / "ctd.parquet", index=False)
    ddi = tagged("CiC", "cic")
    # descriptions are written for the original direction; keep that order for the text
    desc_txt = pd.read_parquet(PROC / "ddi_types.parquet")
    a, b = desc_txt["head"].values, desc_txt["tail"].values
    desc_txt["u"], desc_txt["v"] = np.where(a < b, a, b), np.where(a < b, b, a)
    ddi = ddi.merge(desc_txt.rename(columns={"head": "h0", "tail": "t0"}), left_on=["head", "tail"],
                    right_on=["u", "v"], how="left")
    ddi = ddi[["h0", "t0", "description", "split"]].rename(columns={"h0": "head", "t0": "tail"})
    ddi.to_parquet(APP / "ddi.parquet", index=False)

    np.save(APP / "scores_ctd.npy", S_ctd.astype(np.float32))
    np.save(APP / "scores_cic.npy", S_cic.astype(np.float16) if np.abs(S_cic).max() < 6e4 else S_cic.astype(np.float32))
    (APP / "meta.json").write_text(json.dumps({"compounds": data.compounds.tolist(), "diseases": data.diseases.tolist(),
                                               "model_ctd": m_ctd, "model_cic": m_cic}))
    t = tbl.copy(); t["model"] = t["model"]
    t.to_csv(APP / "metrics.csv", index=False)
    for f in ["graph_stats.json", "drug_communities_summary.csv", "disease_communities.csv"]:
        shutil.copy(ART / f, APP / f)
    for f in FIG.glob("*.png"):
        shutil.copy(f, APP / "figures" / f.name)
    print("app data exported:", sum(f.stat().st_size for f in APP.rglob("*") if f.is_file()) / 1e6, "MB")


if __name__ == "__main__":
    main()
