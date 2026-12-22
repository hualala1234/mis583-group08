
import torch.nn.functional as F

from phase_b_pairwise_v1 import PairwiseRelationNetwork


class NormalizedPairwiseRelationNetwork(
    PairwiseRelationNetwork
):

    def __init__(
        self,
        input_dim=1024,
        hidden_dim=128,
        eps=1e-5
    ):

        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim
        )

        self.eps = eps

    def forward(self, h, valid_mask):

        # Non-affine Layer Normalization
        # 每件商品獨立在 feature dimension 上正規化

        h_normalized = F.layer_norm(
            h,
            normalized_shape=(h.shape[-1],),
            weight=None,
            bias=None,
            eps=self.eps
        )

        # 保留原始 Pairwise Feature Construction、
        # Relation MLP、Mask 與 Symmetry 邏輯

        return super().forward(
            h_normalized,
            valid_mask
        )
