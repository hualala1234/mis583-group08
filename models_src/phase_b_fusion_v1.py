
import math
import torch
import torch.nn as nn


class RelationGatedResidualFusion(nn.Module):

    def __init__(
        self,
        input_dim=1024,
        fusion_dim=128,
        relation_bias_init=1.0,
        gamma_mid_init=0.1,
        gamma_reg_init=0.1
    ):

        super().__init__()

        self.input_dim = input_dim
        self.fusion_dim = fusion_dim

        # Q / K / V Projection
        self.W_Q = nn.Linear(
            input_dim, fusion_dim, bias=False
        )

        self.W_K = nn.Linear(
            input_dim, fusion_dim, bias=False
        )

        self.W_V = nn.Linear(
            input_dim, fusion_dim, bias=False
        )

        # 將聚合後的關係資訊映射回 1024 維
        self.W_u = nn.Linear(
            fusion_dim, input_dim, bias=False
        )

        # Learnable scalar parameters
        self.w_b = nn.Parameter(
            torch.tensor(float(relation_bias_init))
        )

        self.gamma_mid = nn.Parameter(
            torch.tensor(float(gamma_mid_init))
        )

        self.gamma_reg = nn.Parameter(
            torch.tensor(float(gamma_reg_init))
        )

    def forward(
        self,
        h,
        h_cls,
        relations,
        valid_mask
    ):

        """
        Parameters
        ----------
        h : [B, N, D]
            Contextualized item representations.

        h_cls : [B, D]
            CLS representation.

        relations : [B, N, N]
            Pairwise relation scores.

        valid_mask : [B, N]
            True for valid items.

        Returns
        -------
        h_mid : [B, N, D]
            Fused item representations.

        g_outfit : [B, D]
            Fused outfit representation.

        delta : [B, N, D]
            Relation-based residual.

        attention : [B, N, N]
            Relation-biased attention weights.
        """

        B, N, D = h.shape

        assert D == self.input_dim
        assert h_cls.shape == (B, D)
        assert relations.shape == (B, N, N)
        assert valid_mask.shape == (B, N)

        valid_mask = valid_mask.bool()

        # ----------------------------------------------------
        # A. Valid Neighbor Mask
        # ----------------------------------------------------

        pair_mask = (
            valid_mask.unsqueeze(2)
            & valid_mask.unsqueeze(1)
        )

        diagonal = torch.eye(
            N,
            dtype=torch.bool,
            device=h.device
        )

        pair_mask = (
            pair_mask & ~diagonal.unsqueeze(0)
        )

        has_neighbors = pair_mask.any(
            dim=-1, keepdim=True
        )

        # 排除 Padding 與 Self-relation
        relations = relations.masked_fill(
            ~pair_mask, 0.0
        )

        # ----------------------------------------------------
        # B. Q / K / V Projection
        # ----------------------------------------------------

        q = self.W_Q(h)
        k = self.W_K(h)
        v = self.W_V(h)

        # [B, N, fusion_dim]

        # ----------------------------------------------------
        # C. Relation-biased Attention
        # ----------------------------------------------------

        logits = (
            torch.matmul(
                q, k.transpose(-1, -2)
            ) / math.sqrt(self.fusion_dim)
        )

        logits = logits + self.w_b * relations

        # 排除無效鄰居
        logits = logits.masked_fill(
            ~pair_mask,
            float("-inf")
        )

        # 避免整列都是 -inf 時 Softmax 產生 NaN
        safe_logits = torch.where(
            has_neighbors,
            logits,
            torch.zeros_like(logits)
        )

        attention = torch.softmax(
            safe_logits, dim=-1
        )

        # 無有效鄰居時，整列 Attention 皆為 0
        attention = attention.masked_fill(
            ~pair_mask, 0.0
        )

        # ----------------------------------------------------
        # D. Relation-gated Aggregation
        # ----------------------------------------------------

        gated_attention = (
            attention * relations
        )

        aggregated = torch.matmul(
            gated_attention, v
        )

        # [B, N, fusion_dim]

        delta = self.W_u(aggregated)

        # [B, N, input_dim]

        # Padding 與無有效鄰居的位置不得新增資訊
        delta = delta.masked_fill(
            ~has_neighbors, 0.0
        )

        # ----------------------------------------------------
        # E. MID Residual Fusion
        # ----------------------------------------------------

        h_mid = h + self.gamma_mid * delta

        # ----------------------------------------------------
        # F. Compatibility Residual Fusion
        # ----------------------------------------------------

        valid_count = (
            valid_mask.sum(dim=1, keepdim=True)
            .clamp_min(1)
        )

        pooled_delta = (
            delta * valid_mask.unsqueeze(-1)
        ).sum(dim=1) / valid_count

        g_outfit = (
            h_cls + self.gamma_reg * pooled_delta
        )

        return h_mid, g_outfit, delta, attention
