
from phase_b_model_v1 import PhaseBModel

from phase_b_pairwise_v2 import (
    NormalizedPairwiseRelationNetwork
)


class PhaseBModelV2(PhaseBModel):

    def __init__(
        self,
        model_config,
        device,
        use_relation=False
    ):

        super().__init__(
            model_config=model_config,
            device=device,
            use_relation=use_relation
        )

        if self.use_relation:

            # 保存 V1 Relation MLP 的初始權重
            original_state = (
                self.relation_network.state_dict()
            )

            # 只替換 Relation Network
            self.relation_network = (
                NormalizedPairwiseRelationNetwork(
                    input_dim=model_config["emb_dim"],
                    hidden_dim=128,
                    eps=1e-5
                )
            )

            # V1 / V2 使用完全相同的 MLP 初始權重
            self.relation_network.load_state_dict(
                original_state,
                strict=True
            )
