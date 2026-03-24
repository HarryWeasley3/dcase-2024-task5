from typing import Iterable, List, Optional, Sequence

import torch
from torch import nn
import torch.nn.functional as F


class ResidualTokenProjector(nn.Module):
    """Small residual adapter initialized as identity."""

    def __init__(self, dim: int, rank: int = 64):
        super().__init__()
        rank = max(1, min(int(rank), int(dim)))
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.normal_(self.down.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.down(x))


class MinimalLocalMatcher(nn.Module):
    """Token-bank local matcher with tiny trainable residual projectors."""

    def __init__(self, embedding_dim: int, rank: int = 64, default_topk: int = 4):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.default_topk = max(1, int(default_topk))
        self.query_projector = ResidualTokenProjector(self.embedding_dim, rank=rank)
        self.support_projector = ResidualTokenProjector(self.embedding_dim, rank=rank)
        # Start from roughly prototype-scale logits: sigmoid(-d_pos) before training.
        self.logit_scale_raw = nn.Parameter(torch.zeros(()))
        self.logit_bias = nn.Parameter(torch.zeros(()))

    def project_query(self, x: torch.Tensor) -> torch.Tensor:
        return self.query_projector(x)

    def project_support(self, x: torch.Tensor) -> torch.Tensor:
        return self.support_projector(x)

    def prepare_support_banks(
        self,
        support_sequences: Sequence[torch.Tensor],
        detach: bool = False,
    ) -> List[torch.Tensor]:
        banks: List[torch.Tensor] = []
        for seq in support_sequences:
            if seq is None or seq.numel() == 0:
                continue
            proj = self.project_support(seq)
            if detach:
                proj = proj.detach()
            banks.append(proj)
        return banks

    @staticmethod
    def _sqdist_matrix(query: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        q_norm = torch.sum(query * query, dim=-1, keepdim=True)
        b_norm = torch.sum(bank * bank, dim=-1).unsqueeze(0)
        dots = torch.matmul(query, bank.transpose(0, 1))
        return (q_norm + b_norm - 2.0 * dots).clamp_min(0.0)

    def distance_projected(
        self,
        query_tokens: torch.Tensor,
        support_banks: Sequence[torch.Tensor],
        topk: Optional[int] = None,
    ) -> torch.Tensor:
        if query_tokens.dim() == 3:
            batch, steps, dim = query_tokens.shape
            flat_query = query_tokens.reshape(batch * steps, dim)
            flat_out = self.distance_projected(flat_query, support_banks, topk=topk)
            return flat_out.view(batch, steps)
        if query_tokens.dim() != 2:
            raise ValueError(f"Expected query_tokens to be [N, D] or [B, T, D], got {query_tokens.shape}")
        if len(support_banks) == 0:
            return torch.full(
                (query_tokens.shape[0],),
                fill_value=float("inf"),
                device=query_tokens.device,
                dtype=query_tokens.dtype,
            )

        k_default = self.default_topk if topk is None else int(topk)
        best = None
        for bank in support_banks:
            if bank.numel() == 0:
                continue
            k = max(1, min(int(k_default), int(bank.shape[0])))
            d = self._sqdist_matrix(query_tokens, bank)
            local = torch.topk(d, k=k, largest=False, dim=1).values.mean(dim=1)
            best = local if best is None else torch.minimum(best, local)
        if best is None:
            best = torch.full(
                (query_tokens.shape[0],),
                fill_value=float("inf"),
                device=query_tokens.device,
                dtype=query_tokens.dtype,
            )
        return best

    def distance_to_projected_reference(
        self,
        query_tokens: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if query_tokens.dim() == 3:
            return torch.sum((query_tokens - reference.unsqueeze(0).unsqueeze(0)) ** 2, dim=-1)
        return torch.sum((query_tokens - reference.unsqueeze(0)) ** 2, dim=-1)

    def margin_logits(
        self,
        d_pos: torch.Tensor,
        d_neg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        scale = F.softplus(self.logit_scale_raw) + 1e-6
        if d_neg is None:
            return self.logit_bias - scale * d_pos
        return self.logit_bias + scale * (d_neg - d_pos)

    def probabilities(
        self,
        d_pos: torch.Tensor,
        d_neg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.sigmoid(self.margin_logits(d_pos=d_pos, d_neg=d_neg))
