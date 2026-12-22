
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import VICTOR

from phase_b_pairwise_v1 import (
    PairwiseRelationNetwork
)

from phase_b_fusion_v1 import (
    RelationGatedResidualFusion
)


class PhaseBModel(nn.Module):

    def __init__(
        self,
        model_config,
        device,
        use_relation=False
    ):

        super().__init__()

        self.use_relation = use_relation
        self.max_items = model_config["limit_items"]

        # 保留完整官方 VICTOR
        self.backbone = VICTOR(
            device=device,
            **model_config
        )

        if self.use_relation:

            self.relation_network = PairwiseRelationNetwork(
                input_dim=model_config["emb_dim"],
                hidden_dim=128
            )

            self.fusion = RelationGatedResidualFusion(
                input_dim=model_config["emb_dim"],
                fusion_dim=128,
                relation_bias_init=1.0,
                gamma_mid_init=0.1,
                gamma_reg_init=0.1
            )

        else:

            self.relation_network = None
            self.fusion = None

    def forward(self, x, pad):

        B, N, D = x.shape

        positions = torch.arange(
            N, device=x.device
        ).unsqueeze(0)

        valid_mask = (
            positions >= pad.long().reshape(-1, 1)
        )

        # ----------------------------------------------------
        # M0-CTRL：直接執行官方 VICTOR Forward
        # ----------------------------------------------------

        if not self.use_relation:

            pred_reg, pred_mid = self.backbone(x, pad)

            return {
                "pred_reg": pred_reg.reshape(B, 1),
                "pred_mid": pred_mid.reshape(B, N),
                "relations": None,
                "valid_mask": valid_mask
            }

        # ----------------------------------------------------
        # M1 系列：保留官方 Transformer
        # ----------------------------------------------------

        backbone = self.backbone

        cls = backbone.class_token.expand(
            B, -1, -1
        )

        tokens = torch.cat([cls, x], dim=1)

        # 沿用官方：不加入 Attention Padding Mask
        tokens = backbone.transformer(tokens)

        h_cls = tokens[:, 0, :]
        h_items = tokens[:, 1:, :]

        # ----------------------------------------------------
        # Pairwise Relation Network
        # ----------------------------------------------------

        relations, pair_mask = self.relation_network(
            h_items,
            valid_mask
        )

        # ----------------------------------------------------
        # Relation-Gated Residual Fusion
        # ----------------------------------------------------

        h_mid, g_outfit, delta, attention = self.fusion(
            h_items,
            h_cls,
            relations,
            valid_mask
        )

        # ----------------------------------------------------
        # 官方 Compatibility Head
        # ----------------------------------------------------

        z = backbone.layer_norm(g_outfit)
        z = backbone.dropout(z)
        z = backbone.fcl(z)
        z = backbone.gelu(z)
        z = backbone.dropout(z)

        pred_reg = backbone.output_score(z)

        # ----------------------------------------------------
        # 官方 Position-specific MID Heads
        # ----------------------------------------------------

        mid_logits = []

        for i in range(self.max_items):

            z = backbone.layer_norms_mid[i](
                h_mid[:, i, :]
            )

            z = backbone.dropout(z)
            z = backbone.gelu(z)

            logits = backbone.output_mid_list[i](z)

            mid_logits.append(logits)

        pred_mid = torch.cat(mid_logits, dim=1)

        return {
            "pred_reg": pred_reg,
            "pred_mid": pred_mid,
            "relations": relations,
            "pair_mask": pair_mask,
            "valid_mask": valid_mask,
            "delta": delta,
            "attention": attention
        }


def phase_b_base_loss(outputs, y_reg, y_mid, alpha=0.2):

    loss_reg = F.mse_loss(
        outputs["pred_reg"].reshape_as(y_reg),
        y_reg
    )

    item_loss = F.binary_cross_entropy_with_logits(
        outputs["pred_mid"].reshape_as(y_mid),
        y_mid,
        reduction="none"
    )

    mask = outputs["valid_mask"]

    loss_mid = (
        (item_loss * mask).sum(dim=1)
        / mask.sum(dim=1).clamp_min(1)
    ).mean()

    base_loss = loss_reg + alpha * loss_mid

    return base_loss, loss_reg, loss_mid
