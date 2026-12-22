
import torch
import torch.nn as nn


class PairwiseRelationNetwork(nn.Module):

    def __init__(self, input_dim=1024, hidden_dim=128):

        super().__init__()

        self.input_dim = input_dim

        self.relation_mlp = nn.Sequential(
            nn.Linear(input_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, h, valid_mask):

        """
        Parameters
        ----------
        h : Tensor [B, N, D]
            Contextualized item representations.

        valid_mask : BoolTensor [B, N]
            True for real items, False for padding.

        Returns
        -------
        relations : Tensor [B, N, N]
            Symmetric pairwise relation scores.

        pair_mask : BoolTensor [B, N, N]
            Valid non-diagonal item pairs.
        """

        B, N, D = h.shape

        assert D == self.input_dim
        assert valid_mask.shape == (B, N)

        valid_mask = valid_mask.bool()

        # ----------------------------------------------------
        # A. 建立有效 Pair Mask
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

        pair_mask = pair_mask & (~diagonal.unsqueeze(0))

        # ----------------------------------------------------
        # B. 只保留上三角的有效 Pairs
        # ----------------------------------------------------

        upper_mask = torch.triu(
            pair_mask,
            diagonal=1
        )

        b, i, j = torch.where(upper_mask)

        # 若沒有合法 Pair，返回零矩陣
        if b.numel() == 0:

            relations = h.new_zeros(
                (B, N, N)
            ) + h.sum() * 0.0

            return relations, pair_mask

        # ----------------------------------------------------
        # C. 取得有效商品特徵
        # ----------------------------------------------------

        h_i = h[b, i]
        h_j = h[b, j]

        # Shape: [Number of valid pairs, D]

        # ----------------------------------------------------
        # D. 建立對稱 Pairwise Features
        # ----------------------------------------------------

        pair_features = torch.cat([
            h_i + h_j,
            torch.abs(h_i - h_j),
            h_i * h_j
        ], dim=-1)

        # Shape: [Number of valid pairs, 3D]

        # ----------------------------------------------------
        # E. 預測 Relation Scores
        # ----------------------------------------------------

        scores = self.relation_mlp(
            pair_features
        ).squeeze(-1)

        # Shape: [Number of valid pairs]

        # ----------------------------------------------------
        # F. 建立對稱 Relation Matrix
        # ----------------------------------------------------

        flat_ij = b * N * N + i * N + j
        flat_ji = b * N * N + j * N + i

        flat_indices = torch.cat([
            flat_ij,
            flat_ji
        ])

        flat_scores = torch.cat([
            scores,
            scores
        ])

        relations = h.new_zeros(B * N * N).scatter(
            dim=0,
            index=flat_indices,
            src=flat_scores.to(h.dtype)
        )

        relations = relations.reshape(B, N, N)

        return relations, pair_mask
