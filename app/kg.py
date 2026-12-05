"""Knowledge-graph helpers for the app: loading, neighbourhoods and
path-based explanations of predictions (degree-weighted path count, the
DWPC idea from Himmelstein et al. 2017)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"

REL = {"CtD": "treats", "CpD": "palliates", "CrC": "resembles", "CbG": "binds",
       "CuG": "upregulates", "CdG": "downregulates", "CcSE": "causes",
       "PCiC": "includes", "DaG": "associates with", "DuG": "upregulates",
       "DdG": "downregulates", "DrD": "resembles", "DpS": "presents",
       "DlA": "localizes to", "GiG": "interacts with", "GpPW": "participates in",
       "CiC": "interacts with (DDI)"}

SYMMETRIC = {"CrC", "DrD", "GiG", "CiC"}

KIND_COLOR = {"Compound": "#2a78d6", "Disease": "#eb6834", "Gene": "#1baf7a",
              "Side Effect": "#eda100", "Pathway": "#e87ba4", "Pharmacologic Class": "#008300",
              "Anatomy": "#6250d6", "Symptom": "#e34948"}


class KG:
    def __init__(self):
        self.nodes = pd.read_parquet(DATA / "nodes.parquet")
        self.edges = pd.read_parquet(DATA / "edges.parquet")
        self.meta = json.loads((DATA / "meta.json").read_text())
        ids, names, kinds = self.nodes.id.tolist(), self.nodes.name.tolist(), self.nodes.kind.tolist()
        self.name = dict(zip(ids, names))
        self.kind = dict(zip(ids, kinds))
        self.deg = dict(zip(ids, self.nodes.degree.tolist()))
        self.compounds = np.array(self.meta["compounds"], dtype=object)
        self.diseases = np.array(self.meta["diseases"], dtype=object)
        self.c_pos = {c: i for i, c in enumerate(self.meta["compounds"])}
        self.d_pos = {d: i for i, d in enumerate(self.meta["diseases"])}
        self.S_ctd = np.load(DATA / "scores_ctd.npy").astype(np.float32)
        self.S_cic = np.load(DATA / "scores_cic.npy").astype(np.float32)
        self.ddi = pd.read_parquet(DATA / "ddi.parquet")
        self.ctd = pd.read_parquet(DATA / "ctd.parquet")
        # CSR adjacency over integer node ids (both directions, relation code, direction flag)
        self.ids = np.array(ids, dtype=object)
        self.idx = {n: i for i, n in enumerate(ids)}
        self.kinds = np.array(kinds, dtype=object)
        self.degs = self.nodes.degree.to_numpy(np.float64)

        def codes(col):
            c = self.edges[col].astype("category")
            lut = np.array([self.idx[x] for x in c.cat.categories.tolist()])
            return lut[c.cat.codes.to_numpy()]

        rc = self.edges.relation.astype("category")
        self.rel_names = rc.cat.categories.tolist()
        h, t, r = codes("head"), codes("tail"), rc.cat.codes.to_numpy()
        src, dst = np.r_[h, t], np.r_[t, h]
        rel, fwd = np.r_[r, r], np.r_[np.ones(len(h), bool), np.zeros(len(h), bool)]
        o = np.argsort(src, kind="stable")
        self.dst, self.rel, self.fwd = dst[o], rel[o], fwd[o]
        self.indptr = np.searchsorted(src[o], np.arange(len(self.ids) + 1))
        sym = np.array([n in SYMMETRIC for n in self.rel_names])
        self.fwd |= sym[self.rel]          # symmetric relations have no direction
        dk = list(zip(self.ddi["head"].tolist(), self.ddi["tail"].tolist()))
        self.ddi_desc = dict(zip(dk, self.ddi.description.tolist()))
        self.ddi_split = dict(zip(dk, self.ddi.split.tolist()))
        self.ctd_split = dict(zip(zip(self.ctd["head"].tolist(), self.ctd["tail"].tolist()),
                                  self.ctd.split.tolist()))
        # score percentiles for calibrated, readable scores
        self.ctd_sorted = np.sort(self.S_ctd.ravel())
        iu = np.triu_indices(len(self.compounds), 1)
        self.cic_sorted = np.sort(self.S_cic[iu])

    # ------------------------------------------------------------------
    def label(self, nid: str) -> str:
        return f"{self.name[nid]}"

    def pct_ctd(self, s: float) -> float:
        return 100 * np.searchsorted(self.ctd_sorted, s) / len(self.ctd_sorted)

    def pct_cic(self, s: float) -> float:
        return 100 * np.searchsorted(self.cic_sorted, s) / len(self.cic_sorted)

    def ddi_lookup(self, a: str, b: str):
        key = (a, b) if (a, b) in self.ddi_desc else (b, a)
        if key not in self.ddi_desc:
            return None, None
        desc = self.ddi_desc[key].replace("#Drug1", self.name[key[0]]).replace("#Drug2", self.name[key[1]])
        return desc, self.ddi_split[key]

    def ctd_lookup(self, c: str, d: str):
        return self.ctd_split.get((c, d))

    def _nbr(self, i: int) -> np.ndarray:
        return self.dst[self.indptr[i]:self.indptr[i + 1]]

    def drug_classes(self, c: str) -> str:
        nb = np.unique(self._nbr(self.idx[c]))
        return ", ".join(self.name[self.ids[n]] for n in nb if self.kinds[n] == "Pharmacologic Class")

    # ------------------------------------------------------------------
    def rel_text(self, a: str, b: str) -> str:
        i, j = self.idx[a], self.idx[b]
        sl = slice(self.indptr[i], self.indptr[i + 1])
        hit = np.where(self.dst[sl] == j)[0]
        if not len(hit):
            return ""
        k = sl.start + hit[0]
        r = REL[self.rel_names[self.rel[k]]]
        return r if self.fwd[k] else f"← {r}"

    def explain(self, s: str, t: str, max_len: int = 3, top: int = 15):
        """Enumerate paths s -> t of length 2..3 and weight each by
        prod(degree of inner nodes)^-0.5 so that specific connections (a
        rare shared target) outrank generic ones (a hub gene)."""
        si, ti = self.idx[s], self.idx[t]
        Ns = np.unique(self._nbr(si)); Ns = Ns[Ns != ti]
        Nt = np.unique(self._nbr(ti)); Nt = Nt[Nt != si]
        w = self.degs ** -0.5
        paths = [((si, x, ti), w[x]) for x in np.intersect1d(Ns, Nt)]
        if max_len >= 3 and len(Ns):
            lens = self.indptr[Ns + 1] - self.indptr[Ns]
            X = np.repeat(Ns, lens)
            Y = np.concatenate([self._nbr(x) for x in Ns])
            m = np.isin(Y, Nt) & (Y != si) & (Y != X)
            pairs = np.unique(np.stack([X[m], Y[m]], 1), axis=0) if m.any() else np.empty((0, 2), int)
            paths += [((si, x, y, ti), w[x] * w[y]) for x, y in pairs]
        paths = [(tuple(self.ids[n] for n in p), v) for p, v in paths]
        paths.sort(key=lambda p: -p[1])
        total = sum(p[1] for p in paths) or 1.0
        # metapath summary: which kinds of evidence connect the two
        mp = defaultdict(lambda: [0, 0.0])
        for p, w in paths:
            key = " → ".join(self.kind[n] for n in p)
            mp[key][0] += 1; mp[key][1] += w
        summary = pd.DataFrame([{"metapath": k, "paths": v[0], "share of evidence (%)": 100 * v[1] / total}
                                for k, v in mp.items()]).sort_values("share of evidence (%)", ascending=False) \
            if mp else pd.DataFrame(columns=["metapath", "paths", "share of evidence (%)"])
        rows = []
        for p, w in paths[:top]:
            txt = self.name[p[0]]
            for a, b in zip(p, p[1:]):
                txt += f"  —[{self.rel_text(a, b)}]→  {self.name[b]}"
            rows.append({"path": txt, "metapath": " → ".join(self.kind[n] for n in p),
                         "weight": w / total * 100, "nodes": p})
        return rows, summary, len(paths)

    def neighbours(self, nid: str):
        i = self.idx[nid]
        sl = slice(self.indptr[i], self.indptr[i + 1])
        nb, rel, fwd = self.dst[sl], self.rel[sl], self.fwd[sl]
        rn = np.array([REL[r] for r in self.rel_names])[rel]
        return pd.DataFrame({"relation": np.where(fwd, rn, np.char.add(rn.astype(str), " (incoming)")),
                             "neighbour": [self.name[self.ids[n]] for n in nb], "type": self.kinds[nb],
                             "id": self.ids[nb], "degree": self.degs[nb].astype(int)})


def pyvis_html(kg: KG, node_ids, edges, height=520, focus=()):
    """edges: iterable of (a, b, label)."""
    from pyvis.network import Network
    net = Network(height=f"{height}px", width="100%", bgcolor="#fcfcfb", font_color="#0b0b0b",
                  cdn_resources="in_line")
    net.barnes_hut(gravity=-6000, spring_length=140)
    for n in node_ids:
        net.add_node(n, label=kg.name[n][:28], title=f"{kg.kind[n]}: {kg.name[n]} (degree {kg.deg[n]})",
                     color=KIND_COLOR.get(kg.kind[n], "#898781"),
                     size=26 if n in focus else 14, borderWidth=3 if n in focus else 1)
    for a, b, lab in edges:
        net.add_edge(a, b, title=lab, label=lab if len(edges) < 40 else "", color="#c3c2b7",
                     font={"size": 9, "color": "#52514e", "strokeWidth": 0})
    net.set_options('{"interaction": {"hover": true}, "physics": {"stabilization": {"iterations": 150}}}')
    return net.generate_html()
