"""Relational GCN (Schlichtkrull et al. 2018) encoder + DistMult decoder,
implemented with PyTorch Geometric.

* Encoder: learnable node embeddings -> 2 x RGCNConv (34 relation types:
  17 relations + their inverses, basis decomposition) -> node representations.
* Decoder: DistMult  score(h, r, t) = <z_h, w_r, z_t>.
* Training avoids label leakage: at every epoch the edges used as supervision
  targets are removed from the message-passing graph.
* Negatives are type-constrained (a corrupted tail of "treats" is always
  another Disease, etc.).
"""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import RGCNConv

from common import ART, eval_cic, eval_ctd, load, report, save_scores

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(3)
DIM, EPOCHS, EVAL_EVERY, NEG = 64, 300, 10, 4


class RGCN(nn.Module):
    def __init__(self, n_nodes, n_rel):
        super().__init__()
        self.emb = nn.Embedding(n_nodes, DIM)
        nn.init.xavier_uniform_(self.emb.weight)
        self.c1 = RGCNConv(DIM, DIM, 2 * n_rel, num_bases=8)
        self.c2 = RGCNConv(DIM, DIM, 2 * n_rel, num_bases=8)
        self.rel = nn.Parameter(torch.randn(n_rel, DIM) * 0.1 + 1.0)

    def encode(self, ei, et):
        x = self.emb.weight
        h = F.relu(self.c1(x, ei, et))
        h = F.dropout(h, 0.2, self.training)
        return self.c2(h, ei, et) + x          # residual keeps node identity

    def score(self, z, h, r, t):
        return (z[h] * self.rel[r] * z[t]).sum(-1)


def main():
    data = load()
    nid = {n: i for i, n in enumerate(data.nodes.id)}
    kind = data.nodes.kind.values
    rels = sorted(data.train.relation.unique())
    r2i = {r: i for i, r in enumerate(rels)}
    tr = data.train
    H = torch.tensor(tr["head"].map(nid).values)
    R = torch.tensor(tr.relation.map(r2i).values)
    T = torch.tensor(tr["tail"].map(nid).values)
    nR = len(rels)

    # candidate pools for type-constrained negatives
    pools = {k: torch.tensor(np.where(kind == k)[0]) for k in np.unique(kind)}
    tail_pool = {r2i[r]: pools[kind[nid[tr[tr.relation == r]["tail"].iloc[0]]]] for r in rels}
    head_pool = {r2i[r]: pools[kind[nid[tr[tr.relation == r]["head"].iloc[0]]]] for r in rels}

    def corrupt(pool_map, rr):
        out = torch.empty_like(rr)
        for r in rr.unique().tolist():
            m = rr == r
            p = pool_map[r]
            out[m] = p[torch.randint(len(p), (int(m.sum()),))]
        return out

    def graph(mask):
        h, r, t = H[mask], R[mask], T[mask]
        ei = torch.cat([torch.stack([h, t]), torch.stack([t, h])], 1)
        et = torch.cat([r, r + nR])
        return ei, et

    idx_ctd = torch.where(R == r2i["CtD"])[0]
    idx_cic = torch.where(R == r2i["CiC"])[0]
    idx_oth = torch.where((R != r2i["CtD"]) & (R != r2i["CiC"]))[0]
    full_ei, full_et = graph(torch.ones(len(H), dtype=torch.bool))

    model = RGCN(len(nid), nR)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    c_idx = torch.tensor([nid[c] for c in data.compounds])
    d_idx = torch.tensor([nid[d] for d in data.diseases])

    @torch.no_grad()
    def matrices():
        model.eval()
        z = model.encode(full_ei, full_et)
        zc, zd = z[c_idx], z[d_idx]
        S_ctd = ((zc * model.rel[r2i["CtD"]]) @ zd.T).numpy()
        S_cic = ((zc * model.rel[r2i["CiC"]]) @ zc.T).numpy()
        model.train()
        return S_ctd, (S_cic + S_cic.T) / 2

    best = {"ctd": (-1, None, 0), "cic": (-1, None, 0)}
    history, t0 = [], time.time()
    for ep in range(1, EPOCHS + 1):
        # supervision targets: half of the treats edges, a sample of DDI and others
        sup = torch.cat([idx_ctd[torch.randperm(len(idx_ctd))[: len(idx_ctd) // 2]],
                         idx_cic[torch.randint(len(idx_cic), (6000,))],
                         idx_oth[torch.randint(len(idx_oth), (6000,))]])
        mask = torch.ones(len(H), dtype=torch.bool)
        mask[sup] = False
        ei, et = graph(mask)
        z = model.encode(ei, et)

        h, r, t = H[sup].repeat(NEG + 1), R[sup].repeat(NEG + 1), T[sup].repeat(NEG + 1)
        n = len(sup)
        y = torch.zeros(len(h)); y[:n] = 1
        neg = torch.arange(len(h)) >= n
        flip = neg & (torch.rand(len(h)) < 0.5)
        t = torch.where(neg & ~flip, corrupt(tail_pool, r), t)
        h = torch.where(flip, corrupt(head_pool, r), h)
        w = torch.ones(len(h)); w[r == r2i["CtD"]] = 5.0     # focus on repurposing
        loss = F.binary_cross_entropy_with_logits(model.score(z, h, r, t), y, weight=w)
        loss = loss + 1e-5 * (z.pow(2).mean() + model.rel.pow(2).mean())
        opt.zero_grad(); loss.backward(); opt.step()

        if ep % EVAL_EVERY == 0:
            S_ctd, S_cic = matrices()
            v1, v2 = eval_ctd(S_ctd, data, "valid")["MRR"], eval_cic(S_cic, data, "valid")["MRR"]
            history.append({"epoch": ep, "loss": float(loss), "ctd_valid_MRR": v1,
                            "cic_valid_MRR": v2, "time_s": time.time() - t0})
            print(json.dumps(history[-1]), flush=True)
            if v1 > best["ctd"][0]: best["ctd"] = (v1, S_ctd, ep)
            if v2 > best["cic"][0]: best["cic"] = (v2, S_cic, ep)

    save_scores("RGCN", best["ctd"][1], best["cic"][1])
    report("RGCN", best["ctd"][1], best["cic"][1], data,
           extra={"best_epoch_ctd": best["ctd"][2], "best_epoch_cic": best["cic"][2],
                  "dim": DIM, "history": history, "train_time_s": time.time() - t0})
    torch.save(model.state_dict(), ART / "rgcn.pt")


if __name__ == "__main__":
    main()
