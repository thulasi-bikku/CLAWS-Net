"""Loss functions of CLAWS-Net.

* nt_xent          - SimCLR NT-Xent loss used during contrastive pre-training (Eq. 7)
* BinaryFocal /    - focal loss for the malignancy and subtype heads (Eq. 18)
  MulticlassFocal
* pair_margin_loss - contrastive-margin loss on pairs of fused features (Eq. 19)
* subtype_kl       - subtype-aware Kullback-Leibler term (Eq. 20)
* CompositeLoss    - L_total = L_focal + L_margin + lambda * L_KL (Eq. 21)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def nt_xent(z1, z2, temperature=0.07):
    """z1, z2: (B, D) projections of two augmented views of the same B samples."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    B = z1.size(0)
    sim = z @ z.t() / temperature
    sim = sim.masked_fill(torch.eye(2 * B, dtype=torch.bool, device=z.device), float("-inf"))
    target = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z.device)
    return F.cross_entropy(sim, target)


def binary_focal(logit, target, gamma=2.0, alpha=0.25):
    """Focal loss for a single-logit (sigmoid) head. alpha weights the positive class, 1-alpha the negative."""
    target = target.float()
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    p = torch.sigmoid(logit)
    p_t = p * target + (1 - p) * (1 - target)
    a_t = alpha * target + (1 - alpha) * (1 - target)
    return (a_t * (1 - p_t) ** gamma * bce).mean()


def multiclass_focal(logits, target, gamma=2.0, alpha=0.25):
    ce = F.cross_entropy(logits, target, reduction="none")
    p_t = torch.exp(-ce)
    return (alpha * (1 - p_t) ** gamma * ce).mean()


def pair_margin_loss(feat, labels, valid=None, margin=1.0):
    """Contrastive-margin loss over all pairs of a mini-batch.

    feat: (B, D) features (L2-normalised here), labels: (B,) class ids, valid: (B,) bool mask of
    samples that carry a label for this task. y = 1 for pairs of different classes, 0 otherwise."""
    z = F.normalize(feat, dim=1)
    if valid is None:
        valid = torch.ones_like(labels, dtype=torch.bool)
    idx = valid.nonzero(as_tuple=True)[0]
    if idx.numel() < 2:
        return feat.sum() * 0.0
    z, lab = z[idx], labels[idx]
    d = ((z[:, None, :] - z[None, :, :]).pow(2).sum(-1) + 1e-12).sqrt()   # stable gradient at zero distance
    y = (lab[:, None] != lab[None, :]).float()
    iu = torch.triu_indices(len(idx), len(idx), offset=1, device=feat.device)
    d, y = d[iu[0], iu[1]], y[iu[0], iu[1]]
    return 0.5 * (y * F.relu(margin - d) ** 2 + (1 - y) * d ** 2).mean()


def subtype_kl(sub_logits, prior, valid):
    """KL(p_subtype || q_subtype) averaged over samples that have a subtype label."""
    if not valid.any():
        return sub_logits.sum() * 0.0
    logp = F.log_softmax(sub_logits[valid], dim=1)
    return (logp.exp() * (logp - torch.log(prior.clamp_min(1e-8)))).sum(1).mean()


class CompositeLoss(nn.Module):
    """L_total = L_focal + L_margin + lambda_kl * L_KL.

    The focal term is applied to the malignancy head for every sample and to the subtype head for
    the samples with a subtype label (y_sub >= 0). The margin term is evaluated at the malignancy
    level (all samples) and at the subtype level (samples with a subtype label)."""

    def __init__(self, gamma=2.0, alpha=0.25, margin=1.0, lambda_kl=0.1, subtype_prior=None, n_subtypes=3):
        super().__init__()
        self.gamma, self.alpha, self.margin, self.lambda_kl = gamma, alpha, margin, lambda_kl
        prior = subtype_prior if subtype_prior is not None else torch.full((n_subtypes,), 1.0 / n_subtypes)
        self.register_buffer("prior", prior / prior.sum())

    def forward(self, out, y_mal, y_sub):
        has_sub = y_sub >= 0
        l_focal = binary_focal(out["mal"], y_mal, self.gamma, self.alpha)
        if has_sub.any():
            l_focal = l_focal + multiclass_focal(out["sub"][has_sub], y_sub[has_sub], self.gamma, self.alpha)
        l_margin = pair_margin_loss(out["feat"], y_mal, None, self.margin) \
            + pair_margin_loss(out["feat"], y_sub, has_sub, self.margin)
        l_kl = subtype_kl(out["sub"], self.prior, has_sub)
        total = l_focal + l_margin + self.lambda_kl * l_kl
        return total, {"focal": float(l_focal), "margin": float(l_margin), "kl": float(l_kl)}
