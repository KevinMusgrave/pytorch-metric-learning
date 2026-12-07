from typing import Unpack

import torch
from torch import Tensor

from ..distances import BaseDistance, CosineSimilarity
from ..reducers import AvgNonZeroReducer, BaseReducer
from ..types import LossDict, LossOptions, PairIndices
from ..utils import _common
from .generic_pair_loss import GenericPairLoss


class SupConLoss(GenericPairLoss):
    decomposes_by_anchor = True

    def __init__(
        self, temperature: float = 0.1, **options: Unpack[LossOptions]
    ) -> None:
        super().__init__(**options)
        self.temperature = temperature

    def pair_loss(self, mat: Tensor, pairs: PairIndices) -> LossDict:
        pos_mask, neg_mask = self.pair_masks(mat, pairs)
        if not self.distance.is_inverted:
            mat = -mat
        log_prob = _common.masked_log_softmax(
            mat, pos_mask | neg_mask, self.temperature
        )
        positives = pos_mask.sum(dim=1)
        rows = torch.where(positives > 0)[0]
        mean_log_prob_pos = (
            log_prob.masked_fill(~pos_mask, 0).sum(dim=1)[rows] / positives[rows]
        )
        return {"loss": {"losses": (-mean_log_prob_pos).to(mat.dtype), "indices": rows}}

    def default_reducer(self) -> BaseReducer:
        return AvgNonZeroReducer()

    def default_distance(self) -> BaseDistance:
        return CosineSimilarity()
