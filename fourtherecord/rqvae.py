"""Train a CPU audio tokenizer and export catalog-aligned semantic IDs."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from .collisions import export_catalog
from .prepare import OUTPUT
from .quantize import fit_codes


class RQVAE(nn.Module):
    def __init__(self, dimension, latent=32, k=128):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dimension, 128), nn.ReLU(), nn.Linear(128, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, 128), nn.ReLU(), nn.Linear(128, dimension))
        self.books = nn.Parameter(torch.zeros(4, k, latent))

    def forward(self, audio):
        latent = self.encoder(audio)
        residual = latent
        total = torch.zeros_like(latent)
        indices = []
        penalty = latent.new_zeros(())
        for book in self.books:
            distances = book.square().sum(1) - 2 * residual @ book.T
            token = distances.argmin(1)
            vector = book[token]
            penalty = penalty + F.mse_loss(vector, residual.detach())
            penalty = penalty + 0.25 * F.mse_loss(residual, vector.detach())
            total = total + vector
            residual = residual - vector.detach()
            indices.append(token)
        straight_through = latent + (total - latent).detach()
        return self.decoder(straight_through), torch.stack(indices, dim=1), penalty


def train(prepared, output, epochs, k=128):
    torch.manual_seed(107)
    ids = np.load(prepared / "item_ids.npy")
    audio = torch.from_numpy(np.load(prepared / "audio.npy")).float()
    if epochs < 1 or audio.ndim != 2 or len(ids) != len(audio) or not audio.isfinite().all():
        raise ValueError("Expected finite aligned audio vectors and at least one epoch")
    order = torch.randperm(len(audio))
    valid, training = order.tensor_split([max(1, len(ids) // 10)])
    if len(training) < k:
        raise ValueError(f"Need at least {k} training tracks after the holdout")
    model = RQVAE(audio.shape[1], k=k)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(epochs + 3):
        if epoch == 3:
            with torch.no_grad(), threadpool_limits(limits=1):
                encoded = model.encoder(audio[training[:8192]]).numpy()
                _, centers = fit_codes(encoded, k=k)
                model.books.copy_(torch.from_numpy(centers))
            best_loss = float("inf")
        for batch in training[torch.randperm(len(training))].split(512):
            x = audio[batch]
            if epoch < 3:
                loss = F.mse_loss(model.decoder(model.encoder(x)), x)
            else:
                reconstruction, _, penalty = model(x)
                loss = F.mse_loss(reconstruction, x) + penalty
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch >= 3:
            with torch.no_grad():
                error = sum(F.mse_loss(model(audio[b])[0], audio[b], reduction="sum").item()
                            for b in valid.split(512)) / (len(valid) * audio.shape[1])
            if error < best_loss:
                best_loss = error
                best = deepcopy(model.state_dict())
    model.load_state_dict(best)
    with torch.no_grad():
        codes = torch.cat([model(x)[1] for x in audio.split(512)]).to(torch.uint8).numpy()
    weights = {name: value.numpy() for name, value in best.items()}
    export_catalog(output, ids, codes, model.books.shape[1], distance_centers=weights["books"], **weights)
    print(f"Held-out tracks: {len(valid)}, MSE: {best_loss:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=Path("artifacts/rqvae.npz"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--k", type=int, choices=(64, 128, 256), default=128)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.prepared, args.output, args.epochs, args.k)
