from typing import Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from src.models.components.local_matcher import ResidualTokenProjector


class MinimalFrameReferenceScorer(nn.Module):
    """Frame-level positive-vs-negative reference scorer with tiny residual adapters."""

    def __init__(self, embedding_dim: int, rank: int = 64):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.query_projector = ResidualTokenProjector(self.embedding_dim, rank=rank)
        self.reference_projector = ResidualTokenProjector(self.embedding_dim, rank=rank)
        self.logit_scale_raw = nn.Parameter(torch.zeros(()))
        self.logit_bias = nn.Parameter(torch.zeros(()))

    def project_query(self, x: torch.Tensor) -> torch.Tensor:
        return self.query_projector(x)

    def project_reference(self, x: torch.Tensor) -> torch.Tensor:
        return self.reference_projector(x)

    def build_reference(
        self,
        reference_sequences: Sequence[torch.Tensor],
        detach: bool = False,
        return_shot_refs: bool = False,
    ):
        token_chunks: List[torch.Tensor] = []
        shot_refs: List[torch.Tensor] = []
        for seq in reference_sequences:
            if seq is None or seq.numel() == 0:
                continue
            proj = self.project_reference(seq)
            if detach:
                proj = proj.detach()
            token_chunks.append(proj)
            if return_shot_refs:
                shot_refs.append(proj.mean(dim=0))

        if len(token_chunks) == 0:
            centroid = None
        else:
            centroid = torch.cat(token_chunks, dim=0).mean(dim=0)

        if return_shot_refs:
            return centroid, shot_refs
        return centroid

    def distance_to_reference(
        self,
        query_tokens: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if reference is None:
            return torch.full(
                query_tokens.shape[:-1],
                fill_value=float("inf"),
                device=query_tokens.device,
                dtype=query_tokens.dtype,
            )
        if query_tokens.dim() == 3:
            return torch.sum((query_tokens - reference.unsqueeze(0).unsqueeze(0)) ** 2, dim=-1)
        return torch.sum((query_tokens - reference.unsqueeze(0)) ** 2, dim=-1)

    def margin_logits(self, d_pos: torch.Tensor, d_neg: torch.Tensor) -> torch.Tensor:
        scale = F.softplus(self.logit_scale_raw) + 1e-6
        return self.logit_bias + scale * (d_neg - d_pos)

    def probabilities(self, d_pos: torch.Tensor, d_neg: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.margin_logits(d_pos=d_pos, d_neg=d_neg))
