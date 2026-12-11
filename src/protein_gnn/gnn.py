"""GCN, GAT and GIN graph classifiers with one shared training loop.

Every architecture: 3 message-passing layers of width 64, ReLU, dropout, a residual connection after the
first layer, mean and max pooling over the residues, and a two-layer classifier head. Training: Adam,
cross-entropy, early stopping on the validation loss (the weights of the best epoch are kept).
"""

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHS = ["GCN", "GAT", "GIN"]


class GraphNet(nn.Module):
    def __init__(self, arch: str, in_dim: int, hidden: int = 64, layers: int = 3, n_classes: int = 4,
                 dropout: float = 0.2):
        super().__init__()
        from torch_geometric.nn import GATConv, GCNConv, GINConv

        def conv(i, o):
            if arch == "GCN":
                return GCNConv(i, o)
            if arch == "GAT":
                return GATConv(i, o // 4, heads=4)  # 4 heads concatenated back to width o
            if arch == "GIN":
                return GINConv(nn.Sequential(nn.Linear(i, o), nn.ReLU(), nn.Linear(o, o)), train_eps=True)
            raise ValueError(arch)

        self.convs = nn.ModuleList([conv(in_dim if k == 0 else hidden, hidden) for k in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.dropout = dropout
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def embed(self, x, edge_index, batch):
        from torch_geometric.nn import global_max_pool, global_mean_pool

        for k, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h = F.relu(norm(conv(x, edge_index)))
            h = F.dropout(h, self.dropout, self.training)
            x = h if k == 0 else x + h
        return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], 1)

    def forward(self, x, edge_index, batch):
        return self.head(self.embed(x, edge_index, batch))


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> tuple[np.ndarray, float]:
    model.eval()
    probs, loss, n = [], 0.0, 0
    for b in loader:
        b = b.to(device)
        logits = model(b.x, b.edge_index, b.batch)
        loss += F.cross_entropy(logits, b.y, reduction="sum").item()
        n += b.num_graphs
        probs.append(F.softmax(logits, 1).cpu().numpy())
    return np.concatenate(probs), loss / max(1, n)


def train(arch: str, train_data: list, val_data: list, seed: int, device, epochs: int = 200, patience: int = 25,
          lr: float = 1e-3, weight_decay: float = 1e-4, batch_size: int = 32) -> tuple[nn.Module, dict]:
    from torch_geometric.loader import DataLoader

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GraphNet(arch, train_data[0].num_node_features).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    g = torch.Generator().manual_seed(seed)
    tr = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=g)
    va = DataLoader(val_data, batch_size=128)
    best, best_loss, wait, history = None, float("inf"), 0, []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for b in tr:
            b = b.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(b.x, b.edge_index, b.batch), b.y)
            loss.backward()
            opt.step()
            total += loss.item() * b.num_graphs
            n += b.num_graphs
        _, val_loss = predict(model, va, device)
        history.append((epoch, total / n, val_loss))
        if val_loss < best_loss - 1e-4:
            best, best_loss, wait = copy.deepcopy(model.state_dict()), val_loss, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best)
    best_epoch = min(history, key=lambda h: h[2])[0]
    return model, {"epochs": len(history), "best_epoch": best_epoch, "best_val_loss": best_loss,
                   "seconds": time.time() - t0, "history": history}
