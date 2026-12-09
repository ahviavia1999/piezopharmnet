"""Hierarchical point-group multi-task and calibrated view supervision loss for PiezoPharmNet."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class HierarchicalSymmetryLoss(nn.Module):
    """Combines primary piezoelectric BCE with view-level auxiliary BCE and point-group physical hierarchy supervision."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.use_hierarchical = bool(cfg['model'].get('use_hierarchical_loss', True))
        weights = cfg['training']['loss_weights']
        self.w_main = float(weights.get('main_piezo', 1.0))
        self.w_view = float(weights.get('view_auxiliary', 0.25))
        self.w_sohncke = float(weights.get('sohncke_expert', 0.08))
        self.w_polar = float(weights.get('polar_expert', 0.10))
        self.w_achiral_pg = float(weights.get('achiral_pg_expert', 0.06))
        self.w_ratio = float(weights.get('polymorph_ratio', 0.06))

    def forward(self, outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        y_main = batch['labels']
        n = max(1, len(y_main))

        loss_main = F.binary_cross_entropy_with_logits(outputs['logits'], y_main, reduction='sum')
        loss_topo = F.binary_cross_entropy_with_logits(outputs['logit_topo'], y_main, reduction='sum')
        loss_cond = F.binary_cross_entropy_with_logits(outputs['logit_cond'], y_main, reduction='sum')
        loss_moe_piezo = F.binary_cross_entropy_with_logits(outputs['logit_moe_piezo'], y_main, reduction='sum')

        base_sum = self.w_main * loss_main + self.w_view * (loss_topo + loss_cond + loss_moe_piezo)

        if not self.use_hierarchical:
            return base_sum, {'total': float(base_sum.detach()) / n, 'main': float(loss_main.detach()) / n}

        loss_sohncke = F.binary_cross_entropy_with_logits(outputs['logit_sohncke'], batch['y_sohncke'], reduction='sum')
        loss_polar = F.binary_cross_entropy_with_logits(outputs['logit_polar'], batch['y_polar'], reduction='sum')
        loss_achiral_pg = F.binary_cross_entropy_with_logits(outputs['logit_achiral_pg'], batch['y_achiral_pg'], reduction='sum')
        loss_ratio = F.binary_cross_entropy_with_logits(outputs['logit_ratio'], batch['allowed_ratio'], reduction='sum')

        total_sum = (
            base_sum
            + self.w_sohncke * loss_sohncke
            + self.w_polar * loss_polar
            + self.w_achiral_pg * loss_achiral_pg
            + self.w_ratio * loss_ratio
        )

        metrics = {
            'total': float(total_sum.detach()) / n,
            'main': float(loss_main.detach()) / n,
            'sohncke': float(loss_sohncke.detach()) / n,
            'polar': float(loss_polar.detach()) / n,
            'achiral_pg': float(loss_achiral_pg.detach()) / n,
            'ratio': float(loss_ratio.detach()) / n,
        }
        return total_sum, metrics
