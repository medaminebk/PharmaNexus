# Demo video script (about 5 minutes)

Record the screen with OBS Studio, the Windows Game Bar (Win + Alt + R) or Loom, then upload to YouTube (unlisted) or Google Drive and put the link in the submission PDF.
The brief asks to show *the data, the graph, the analysis and the results*. The scenes below follow that order.

| # | Time | Screen | What to say |
|---|------|--------|-------------|
| 1 | 0:00–0:25 | Overview page | "PharmaNexus: drug repurposing and drug–drug interactions with knowledge graphs. Our tool predicts new uses for existing drugs and dangerous drug combinations, and explains every prediction." |
| 2 | 0:25–1:00 | Overview, schema figure + metrics | **Data**: "We merged Hetionet, a biomedical knowledge graph built for repurposing, with DrugBank drug–drug interactions from TDC. Both use DrugBank IDs. The result: 27,888 nodes of 8 types and 608,434 edges of 17 relation types." |
| 3 | 1:00–1:50 | Explore the graph → Entity neighbourhood: pick *Compound → Metformin*, then *Disease → type 2 diabetes mellitus* | **Graph**: show the neighbour bar chart and the interactive network; drag a node. "Metformin binds its targets, treats diabetes and interacts with other drugs." |
| 4 | 1:50–2:30 | Explore → Structure & centrality, then Communities | **Analysis**: "The degree distribution is heavy-tailed. Known drug–disease pairs are 2.2 hops apart vs 2.8 for random pairs. Louvain finds drug communities that match pharmacologic classes (NMI 0.46) without being told." |
| 5 | 2:30–3:40 | Drug repurposing → *Disease → candidate drugs*, choose a disease that shows ✅ rows (e.g. the showcase disease from report §6.2) | **AI results**: "Known treatments are hidden. The ✅ rows are real treatments that were removed before training and that the model found again." Select a candidate in *Explain a candidate* and show the evidence paths + path graph. Then switch to *Drug → candidate diseases* for one drug. |
| 6 | 3:40–4:30 | Drug–drug interactions → medication list (Warfarin, Acetylsalicylic acid, Fluconazole, Simvastatin, Metformin) | "Each pair is labelled known (with the DrugBank description), predicted high/moderate risk, or no interaction expected." Show the pair explanation. Then the *Predicted partners of one drug* tab. |
| 7 | 4:30–5:00 | Model evaluation | "We compared 7 approaches: two graph heuristics, TransE, DistMult, RotatE (PyKEEN), an R-GCN (PyTorch Geometric) and an ensemble, on held-out edges with filtered ranking metrics." Read the headline numbers. Close with the public URL. |

Tips: use 1080p and zoom the browser to 110–125%. Open each page once before recording so it is cached and fast.
