"""Train the GNN on engineered criterion targets and a graph contrastive loss."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional as F

from .config import TrainConfig
from .data import SupplierGraph
from .models import DGIDiscriminator, SupplierGNN


class GNNTrainer:
    """Fit criterion scoring heads and a Deep Graph Infomax encoder."""

    def __init__(
        self,
        model: SupplierGNN,
        epochs: int | None = None,
        lr: float | None = None,
        *,
        cfg: TrainConfig | None = None,
    ):
        self.model = model
        cfg = cfg or TrainConfig()
        self.cfg = replace(
            cfg,
            epochs=cfg.epochs if epochs is None else epochs,
            lr=cfg.lr if lr is None else lr,
        )

    def fit_predict(self, graph: SupplierGraph) -> np.ndarray:
        """Train on the supplier graph and return scores in node order."""
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        device = next(self.model.parameters()).device
        x = graph.x.to(device)
        adj = graph.adj.to(device)
        targets = graph.criterion_y.to(device)

        self.model.train()
        with torch.no_grad():
            embedding_dim = self.model.encode(x, adj).shape[1]
        discriminator = DGIDiscriminator(embedding_dim).to(device)
        optimizer = torch.optim.Adam(
            [*self.model.parameters(), *discriminator.parameters()],
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        for epoch in range(1, cfg.epochs + 1):
            optimizer.zero_grad()
            embeddings, scores = self.model(x, adj)
            shuffled = x[torch.randperm(x.shape[0], device=device)]
            corrupted = self.model.encode(shuffled, adj)
            summary = torch.sigmoid(embeddings.mean(dim=0))

            positive = discriminator(embeddings, summary)
            negative = discriminator(corrupted, summary)
            contrastive_loss = (
                F.binary_cross_entropy_with_logits(positive, torch.ones_like(positive))
                + F.binary_cross_entropy_with_logits(negative, torch.zeros_like(negative))
            ) / 2
            criterion_loss = F.mse_loss(scores, targets)
            loss = criterion_loss + cfg.dgi_loss_weight * contrastive_loss
            loss.backward()
            optimizer.step()

            if cfg.verbose_every and epoch % cfg.verbose_every == 0:
                print(f"Epoch {epoch:>3}/{cfg.epochs}  loss={loss.item():.4f}")

        self.model.eval()
        with torch.no_grad():
            _, scores = self.model(x, adj)
        return scores.cpu().numpy()
