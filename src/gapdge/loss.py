"""Identity-masked contrastive alignment and reconstruction."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F


_batch_ids = ContextVar("gapdge_batch_ids", default=None)


@contextmanager
def batch_identities(drug_ids, cell_ids):
    token = _batch_ids.set((drug_ids, cell_ids))
    try:
        yield
    finally:
        _batch_ids.reset(token)


def info_nce(z1, z2, drug_ids, cell_ids, temperature=0.03):
    """Average the two directions over anchors with eligible negatives."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if z1.ndim != 2 or z1.shape != z2.shape:
        raise ValueError("Expected two aligned [batch, dimension] tensors")
    n = z1.size(0)
    drugs = torch.as_tensor(drug_ids, device=z1.device)
    cells = torch.as_tensor(cell_ids, device=z1.device)
    if drugs.shape != (n,) or cells.shape != (n,):
        raise ValueError("Expected one drug and cell ID per sample")

    negatives = (drugs[:, None] != drugs) & (cells[:, None] != cells)
    valid = negatives.any(dim=1)
    if not valid.any():
        return (z1.float().sum() + z2.float().sum()) * 0.0

    allowed = negatives | torch.eye(n, dtype=torch.bool, device=z1.device)
    labels = torch.arange(n, device=z1.device)[valid]
    with torch.autocast(device_type=z1.device.type, enabled=False):
        a = F.normalize(z1.float(), dim=-1)
        b = F.normalize(z2.float(), dim=-1)
        logits = (a @ b.T / temperature).masked_fill(~allowed, -torch.inf)
        forward = F.cross_entropy(logits[valid], labels)
        reverse = F.cross_entropy(logits.T[valid], labels)
    return (forward + reverse) / 2


def loss_total(
    pred_y, true_y, zc_ctrl, zd, lambda_cl=0.01, temp=0.03, *, drug_ids=None, cell_ids=None
):
    if drug_ids is None and cell_ids is None and _batch_ids.get() is not None:
        drug_ids, cell_ids = _batch_ids.get()
    if drug_ids is None or cell_ids is None:
        raise ValueError("Masked alignment requires both drug and cell IDs")
    pred_loss = F.mse_loss(pred_y.float(), true_y.float())
    loss_cl = info_nce(zd, zc_ctrl, drug_ids, cell_ids, temperature=temp)
    total = pred_loss + lambda_cl * loss_cl
    return total, {"pred_loss": pred_loss.item(), "loss_cl": loss_cl.item()}
