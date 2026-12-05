# 🧬 PharmaNexus: Drug Repurposing & Drug–Drug Interaction Prediction with Knowledge Graphs

🎬 **Demo video:** [video/PharmaNexus_Demo_EN.mp4](https://github.com/medaminebk/PharmaNexus/blob/main/video/PharmaNexus_Demo_EN.mp4) (English) · [French-subtitled walkthrough of the app](video/PharmaNexus_Demo_FR_subtitles.mp4) · 📄 **Report:** [report/DrugRepurposing_KG_Report.pdf](report/DrugRepurposing_KG_Report.pdf)

Run the app locally: `pip install -r requirements.txt` then `streamlit run app/streamlit_app.py`.

> Built on [Tanvir015/drug-repurposing-kg](https://github.com/Tanvir015/drug-repurposing-kg), extended with a **hybrid model** (learned metapath DWPC features + model-score stacking, Rephetio-style) from our second prototype.

## Results (held-out test edges)
| Model | Repurposing MRR | Repurposing Hits@10 | DDI MRR | DDI AUROC |
|---|---|---|---|---|
| Popularity baseline | 0.072 | 16.6 % | 0.051 | 0.872 |
| Metapath heuristic | 0.185 | 37.1 % | 0.075 | 0.911 |
| RotatE | 0.166 | 32.5 % | 0.108 | 0.954 |
| R-GCN | 0.142 | 31.1 % | 0.106 | 0.980 |
| Ensemble | 0.207 | 43.0 % | 0.118 | 0.974 |
| **Hybrid** | **0.245** | **46.4 %** | **0.129** | **0.990** |

Repurposing: the true drug is ranked among all 1,541 drugs (filtered), 151 held-out treatments. DDI: 14,238 held-out interactions.

An online tool that builds a biomedical knowledge graph from **Hetionet** and **DrugBank drug–drug interactions (TDC)**. It explores the graph (degrees, PageRank, Louvain communities, paths), trains **knowledge-graph embeddings (TransE, DistMult, RotatE with PyKEEN)**, a **GNN (R-GCN with PyTorch Geometric)** and a **hybrid model** (logistic regression stacking metapath DWPC features with the model scores, Rephetio-style) to predict

1. **new drug → disease links (drug repurposing)**, and
2. **new drug–drug interactions**.

It also explains every prediction with the graph paths that connect the two entities.

## Repository layout
```
app/                    Streamlit app (all that is needed online)
  streamlit_app.py      user interface (6 pages)
  kg.py                 graph loading, neighbourhoods, path explanations
  data/                 exported graph, score matrices, metrics, figures (~10 MB)
src/                    offline pipeline (run once, on a laptop)
  prepare_data.py       1. build the KG + train/valid/test splits
  explore.py            2. graph statistics, PageRank, communities, paths
  baselines.py          3a. preferential attachment + metapath (DWPC-style) heuristic
  train_kge.py          3b. PyKEEN KG embeddings   (python train_kge.py RotatE 60 128)
  train_rgcn.py         3c. R-GCN + DistMult in PyTorch Geometric
  hybrid.py             3d. learned metapath (DWPC) + model-score stacking (logistic regression)
  evaluate_all.py       4. comparison, ensemble, figures, export to app/data
requirements.txt        dependencies of the app (light: no torch needed online)
.streamlit/config.toml  theme
```

## Reproduce the pipeline
```bash
pip install torch pykeen torch_geometric pandas numpy scikit-learn scipy networkx matplotlib streamlit plotly pyvis
# download the raw data into data/raw/
curl -L -o data/raw/hetionet-nodes.tsv     https://github.com/hetio/hetionet/raw/main/hetnet/tsv/hetionet-v1.0-nodes.tsv
curl -L -o data/raw/hetionet-edges.sif.gz  https://github.com/hetio/hetionet/raw/main/hetnet/tsv/hetionet-v1.0-edges.sif.gz
curl -L -o data/raw/drugbank_ddi.tab       https://dataverse.harvard.edu/api/access/datafile/4139573
cd src
python prepare_data.py && python explore.py && python baselines.py
for m in TransE DistMult RotatE; do python train_kge.py $m 60 128; done
python train_rgcn.py
python hybrid.py
python evaluate_all.py
cd .. && streamlit run app/streamlit_app.py
```

## Deploy on Streamlit Community Cloud (free)
1. Create a **public GitHub repository** and push this folder. `data/raw`, `data/processed` and `artifacts/` are git-ignored; only `app/data` (~10 MB) is needed.
2. Go to <https://share.streamlit.io>, then **Create app → Deploy a public app from GitHub**.
3. Repository = your repo, Branch = `main`, **Main file path = `app/streamlit_app.py`**, then click **Deploy**.
4. After 2–3 minutes you get a public URL such as `https://<name>.streamlit.app`. Put it in the submission PDF.

Alternative: on Hugging Face Spaces, create a Space with the Streamlit SDK, upload the same files, and set `app_file: app/streamlit_app.py` in the Space README.

## Data sources and licences
* Hetionet v1.0: Himmelstein DS et al., *Systematic integration of biomedical knowledge prioritizes drugs for repurposing*, eLife 2017. CC0 for the graph structure.
* DrugBank DDI via Therapeutics Data Commons (Huang K et al., NeurIPS Datasets & Benchmarks 2021), derived from DrugBank (Wishart et al. 2018), for academic use.

*Research prototype, not medical advice.*
