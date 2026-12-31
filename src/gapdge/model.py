"""GAPDGE forward model for pooled drug, dose and gene embeddings."""

import math

import torch
from torch import nn


class GAPDGE(nn.Module):
    def __init__(self, cell_in, drug_in, dose_in, gene_in, latent_dim=128):
        super().__init__()
        if drug_in != dose_in:
            raise ValueError("Drug and dose embeddings must share the same dimension.")

        def encoder(input_dim):
            return nn.Sequential(
                nn.Linear(input_dim, 512),
                nn.GELU(),
                nn.Linear(512, latent_dim),
            )

        self.cell_encoder = encoder(cell_in)
        self.drug_encoder = encoder(drug_in)
        self.gene_encoder = encoder(gene_in)

        self.q_drug = nn.Linear(latent_dim, latent_dim, bias=False)
        self.q_cell = nn.Linear(latent_dim, latent_dim, bias=False)
        self.k_gene = nn.Linear(latent_dim, latent_dim, bias=False)
        self.v_gene = nn.Linear(latent_dim, latent_dim, bias=False)
        self.gene_gate = nn.Sequential(
            nn.Linear(latent_dim, 128, bias=False),
            nn.Tanh(),
            nn.Linear(128, 1, bias=False),
            nn.Sigmoid(),
        )
        self.predictor = nn.Sequential(
            nn.Linear(3 * latent_dim, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    @staticmethod
    def gene_attention(query, keys, values, gates):
        scores = (query @ keys.T) * gates / math.sqrt(query.size(-1))
        return scores.softmax(dim=-1) @ values

    def forward(self, x_ctrl, dose_feat, drug_feat, gene_feat):
        if gene_feat.ndim == 3:
            gene_feat = gene_feat[0]
        if gene_feat.ndim != 2 or gene_feat.size(0) != x_ctrl.size(1):
            raise ValueError("Expected one embedding per expression gene.")

        z_drug = self.drug_encoder(drug_feat * dose_feat.sigmoid())
        z_cell = self.cell_encoder(x_ctrl)
        z_gene = self.gene_encoder(gene_feat)

        keys = self.k_gene(z_gene)
        values = self.v_gene(z_gene)
        gates = self.gene_gate(z_gene).squeeze(-1)
        drug_ctx = self.gene_attention(self.q_drug(z_drug), keys, values, gates)
        cell_ctx = self.gene_attention(self.q_cell(z_cell), keys, values, gates)

        batch, genes = x_ctrl.shape
        features = torch.cat(
            [
                z_gene.expand(batch, -1, -1),
                drug_ctx[:, None].expand(-1, genes, -1),
                cell_ctx[:, None].expand(-1, genes, -1),
            ],
            dim=-1,
        )
        return {
            "y_pred": self.predictor(features).squeeze(-1),
            "zc_ctrl": cell_ctx,
            "zd": drug_ctx,
        }
