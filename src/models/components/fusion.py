from typing import Sequence

import torch
from torch import nn


class BaseFusion(nn.Module):
    """Fusion interface for combining multiple encoder streams."""

    def forward(
        self,
        clip_embeddings: Sequence[torch.Tensor],
        sequence_embeddings: Sequence[torch.Tensor],
        return_sequence: bool = False,
    ) -> torch.Tensor:
        raise NotImplementedError


class IdentityFusion(BaseFusion):
    """Default frozen behavior: use the first encoder stream as-is."""

    def forward(
        self,
        clip_embeddings: Sequence[torch.Tensor],
        sequence_embeddings: Sequence[torch.Tensor],
        return_sequence: bool = False,
    ) -> torch.Tensor:
        if return_sequence:
            if len(sequence_embeddings) == 0:
                raise ValueError("IdentityFusion expects at least one sequence embedding.")
            return sequence_embeddings[0]
        if len(clip_embeddings) == 0:
            raise ValueError("IdentityFusion expects at least one clip embedding.")
        return clip_embeddings[0]


class WeightedSumFusion(BaseFusion):
    """Simple trainable weighted-sum fusion for future multi-encoder experiments."""

    def __init__(self, max_streams: int = 2):
        super().__init__()
        if int(max_streams) < 1:
            raise ValueError(f"max_streams must be >= 1, got {max_streams}")
        self.max_streams = int(max_streams)
        self.logits = nn.Parameter(torch.zeros(self.max_streams))

    def _weights(self, n_streams: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if n_streams < 1:
            raise ValueError("WeightedSumFusion expects at least one stream.")
        if n_streams > self.max_streams:
            raise ValueError(
                f"Received {n_streams} streams, but max_streams={self.max_streams}. "
                "Increase max_streams in the fusion config."
            )
        return torch.softmax(self.logits[:n_streams], dim=0).to(device=device, dtype=dtype)

    def _fuse(self, tensors: Sequence[torch.Tensor]) -> torch.Tensor:
        ref = tensors[0]
        weights = self._weights(len(tensors), ref.device, ref.dtype)
        out = torch.zeros_like(ref)
        for idx, tensor in enumerate(tensors):
            out = out + weights[idx] * tensor
        return out

    def forward(
        self,
        clip_embeddings: Sequence[torch.Tensor],
        sequence_embeddings: Sequence[torch.Tensor],
        return_sequence: bool = False,
    ) -> torch.Tensor:
        if return_sequence:
            return self._fuse(sequence_embeddings)
        return self._fuse(clip_embeddings)
