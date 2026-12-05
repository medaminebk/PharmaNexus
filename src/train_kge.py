"""Knowledge graph embeddings with PyKEEN (TransE, DistMult, ComplEx, RotatE).

All 17 relation types are learned jointly (multi-relational KG), so the
"treats" and "interacts" relations benefit from the gene, side-effect and
pharmacologic-class layers.  "treats" has only 529 training triples among
~580k, so those triples are oversampled.  Model selection: the epoch with the
best validation MRR is kept, separately for each task.

usage:  python train_kge.py RotatE [epochs] [dim]
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from pykeen.models import ComplEx, DistMult, RotatE, TransE
from pykeen.training import SLCWATrainingLoop
from pykeen.triples import TriplesFactory

from common import ART, eval_cic, eval_ctd, load, report, save_scores

MODELS = {"TransE": TransE, "DistMult": DistMult, "ComplEx": ComplEx, "RotatE": RotatE}
CTD_OVERSAMPLE = 20
torch.manual_seed(0)
torch.set_num_threads(3)  # several models are trained in parallel


@torch.no_grad()
def score_matrices(model, tf, data):
    model.eval()
    e2i, r2i = tf.entity_to_id, tf.relation_to_id
    c = torch.tensor([e2i[x] for x in data.compounds])
    d = torch.tensor([e2i[x] for x in data.diseases])

    def full(heads, rel, tails):
        out = np.empty((len(heads), len(tails)), np.float32)
        r = torch.full((len(tails),), r2i[rel])
        for i, h in enumerate(heads):
            hrt = torch.stack([h.repeat(len(tails)), r, tails], 1)
            out[i] = model.score_hrt(hrt).squeeze(-1).numpy()
        return out

    S_ctd = full(c, "CtD", d)
    S_cic = full(c, "CiC", c)
    S_cic = (S_cic + S_cic.T) / 2
    model.train()
    return S_ctd, S_cic


def main():
    name = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    dim = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    chunk = 10
    data = load()

    tr = data.train
    ents = data.nodes.id.tolist()
    rels = sorted(data.train.relation.unique())
    e2i = {e: i for i, e in enumerate(ents)}
    r2i = {r: i for i, r in enumerate(rels)}
    # from_labeled_triples de-duplicates, so build the mapped tensor ourselves
    tr = pd.concat([tr] + [tr[tr.relation == "CtD"]] * (CTD_OVERSAMPLE - 1), ignore_index=True)
    mapped = torch.tensor(np.stack([tr["head"].map(e2i).values, tr.relation.map(r2i).values,
                                    tr["tail"].map(e2i).values], 1), dtype=torch.long)
    tf = TriplesFactory(mapped_triples=mapped, entity_to_id=e2i, relation_to_id=r2i)
    print("training triples incl. oversampling:", tf.num_triples)

    kw = {"embedding_dim": dim, "random_seed": 0, "triples_factory": tf}
    model = MODELS[name](**kw)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loop = SLCWATrainingLoop(model=model, triples_factory=tf, optimizer=opt,
                             negative_sampler_kwargs={"num_negs_per_pos": 8})

    best = {"ctd": (-1, None, 0), "cic": (-1, None, 0)}
    history = []
    t0 = time.time()
    for ep in range(chunk, epochs + 1, chunk):
        losses = loop.train(triples_factory=tf, num_epochs=ep, batch_size=8192,
                            continue_training=ep > chunk, use_tqdm=False)
        S_ctd, S_cic = score_matrices(model, tf, data)
        v_ctd = eval_ctd(S_ctd, data, "valid")["MRR"]
        v_cic = eval_cic(S_cic, data, "valid")["MRR"]
        history.append({"epoch": ep, "loss": float(losses[-1]), "ctd_valid_MRR": v_ctd,
                        "cic_valid_MRR": v_cic, "time_s": time.time() - t0})
        print(json.dumps(history[-1]), flush=True)
        if v_ctd > best["ctd"][0]:
            best["ctd"] = (v_ctd, S_ctd, ep)
        if v_cic > best["cic"][0]:
            best["cic"] = (v_cic, S_cic, ep)

    S_ctd, S_cic = best["ctd"][1], best["cic"][1]
    save_scores(name, S_ctd, S_cic)
    report(name, S_ctd, S_cic, data,
           extra={"best_epoch_ctd": best["ctd"][2], "best_epoch_cic": best["cic"][2],
                  "dim": dim, "history": history, "train_time_s": time.time() - t0})
    torch.save(model.state_dict(), ART / f"kge_{name}.pt")


if __name__ == "__main__":
    main()
