"""Atom / bond importance with GNNExplainer and Integrated Gradients (Captum).
    python -m src.explainability.explain --ckpt results/checkpoints/gin_f1.0_s0.pt --n 5
"""
import argparse, os
import numpy as np
import torch
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch_geometric.explain import Explainer, GNNExplainer
from src.datasets.qm9 import load_qm9, make_splits
from src.models.gnn import build_model
from src.utils import get_device

SYMBOL = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}
MODEL_CFG = dict(mode="regression", task_level="graph", return_type="raw")


def load_checkpoint(path, ds, device):
    ck = torch.load(path, map_location=device)
    a = ck["args"]
    m = build_model(a["model"], in_dim=ds.num_node_features, edge_dim=ds.num_edge_features,
                    hidden=a["hidden"], layers=a["layers"], dropout=a["dropout"])
    m.load_state_dict(ck["state"]); m.to(device).eval()
    return m


def make_explainer(model, method="gnnexplainer"):
    if method == "gnnexplainer":
        return Explainer(model=model, algorithm=GNNExplainer(epochs=200),
                         explanation_type="model", node_mask_type="object",
                         edge_mask_type="object", model_config=MODEL_CFG)
    from torch_geometric.explain import CaptumExplainer  # requires `pip install captum`
    return Explainer(model=model, algorithm=CaptumExplainer("IntegratedGradients"),
                     explanation_type="model", node_mask_type="attributes",
                     edge_mask_type="object", model_config=MODEL_CFG)


def explain_molecule(explainer, data, device):
    data = data.to(device)
    batch = torch.zeros(data.x.size(0), dtype=torch.long, device=device)
    ex = explainer(data.x, data.edge_index, edge_attr=data.edge_attr, batch=batch)
    node = ex.node_mask.detach().abs().sum(-1).cpu().numpy()
    edge = ex.edge_mask.detach().abs().cpu().numpy()
    node = node / (node.max() + 1e-12); edge = edge / (edge.max() + 1e-12)
    return node, edge


def draw(data, node_imp, edge_imp, title, path):
    pos2d = data.pos[:, :2].cpu().numpy()
    G = nx.Graph()
    for i, z in enumerate(data.z.tolist()):
        G.add_node(i, label=SYMBOL.get(z, str(z)))
    ei = data.edge_index.cpu().numpy()
    w = {}
    for k in range(ei.shape[1]):
        key = tuple(sorted((int(ei[0, k]), int(ei[1, k]))))
        w[key] = max(w.get(key, 0.0), float(edge_imp[k]))
    G.add_edges_from(w.keys())
    fig, ax = plt.subplots(figsize=(5, 5))
    nx.draw_networkx_edges(G, {i: pos2d[i] for i in G}, ax=ax,
                           width=[1 + 6 * w[e] for e in G.edges()], edge_color="gray", alpha=0.8)
    nodes = nx.draw_networkx_nodes(G, {i: pos2d[i] for i in G}, ax=ax, node_size=500,
                                   node_color=node_imp, cmap="Reds", vmin=0, vmax=1,
                                   edgecolors="black")
    nx.draw_networkx_labels(G, {i: pos2d[i] for i in G}, labels=nx.get_node_attributes(G, "label"),
                            font_size=9, ax=ax)
    plt.colorbar(nodes, ax=ax, label="atom importance"); ax.set_title(title); ax.axis("off")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def element_importance(explainer, ds, idxs, device):
    """Mean normalised atom importance per element over many molecules."""
    acc = {s: [] for s in SYMBOL.values()}
    for i in idxs:
        d = ds[int(i)]
        node, _ = explain_molecule(explainer, d, device)
        for z, v in zip(d.z.tolist(), node):
            acc[SYMBOL[z]].append(v)
    return {k: float(np.mean(v)) for k, v in acc.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--method", default="gnnexplainer", choices=["gnnexplainer", "ig"])
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--root", default="data/QM9")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    dev = get_device()
    ds = load_qm9(a.root)
    model = load_checkpoint(a.ckpt, ds, dev)
    ex = make_explainer(model, a.method)
    _, _, te = make_splits(len(ds))
    os.makedirs(a.out, exist_ok=True)
    for i in te[:a.n].tolist():
        d = ds[i]
        node, edge = explain_molecule(ex, d, dev)
        draw(d, node, edge, f"QM9 #{i} ({a.method})", os.path.join(a.out, f"explain_{a.method}_{i}.png"))
        print("saved molecule", i)
    print("mean importance per element:", element_importance(ex, ds, te[:50].tolist(), dev))


if __name__ == "__main__":
    main()
