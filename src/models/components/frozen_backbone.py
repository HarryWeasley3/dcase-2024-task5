from typing import Optional, Tuple

import torch
from torch import nn

from src.models.components.fusion import BaseFusion, IdentityFusion


class FrozenFewShotBackbone(nn.Module):
    """Composable encoder+fusion backbone with a frozen default path.

    Default behavior (single encoder + IdentityFusion) is numerically identical to
    directly calling the encoder module used in the current baseline.
    """

    def __init__(
        self,
        primary_encoder: nn.Module,
        fusion: Optional[BaseFusion] = None,
        secondary_encoder: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.primary_encoder = primary_encoder
        self.secondary_encoder = secondary_encoder
        self.fusion = fusion if fusion is not None else IdentityFusion()

    @property
    def proj(self):
        return getattr(self.primary_encoder, "proj", None)

    @property
    def backbone(self):
        return getattr(self.primary_encoder, "backbone", None)

    def get_token_time_stride_sec(self, hop_mel: float, sr: float) -> float:
        fn = getattr(self.primary_encoder, "get_token_time_stride_sec", None)
        if callable(fn):
            return float(fn(hop_mel=hop_mel, sr=sr))
        return float(hop_mel) / float(sr)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError as exc:
            modules = self.__dict__.get("_modules", {})
            primary_encoder = modules.get("primary_encoder")
            if primary_encoder is not None and hasattr(primary_encoder, name):
                return getattr(primary_encoder, name)
            raise exc

    def _forward_encoder(self, encoder: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        try:
            seq = encoder(x, return_sequence=True)
        except TypeError:
            seq = encoder(x)
        if seq.dim() == 2:
            clip = seq
            seq = seq.unsqueeze(1)
        elif seq.dim() == 3:
            clip = seq.mean(dim=1)
        else:
            raise ValueError(
                f"Encoder output must be 2D or 3D tensor, got shape={tuple(seq.shape)}"
            )
        return clip, seq

    def forward(self, x: torch.Tensor, return_sequence: bool = False):
        # Fast path for baseline-equivalent single encoder use.
        if self.secondary_encoder is None and isinstance(self.fusion, IdentityFusion):
            try:
                return self.primary_encoder(x, return_sequence=return_sequence)
            except TypeError:
                clip, seq = self._forward_encoder(self.primary_encoder, x)
                return seq if return_sequence else clip

        clip_a, seq_a = self._forward_encoder(self.primary_encoder, x)
        clip_streams = [clip_a]
        seq_streams = [seq_a]
        if self.secondary_encoder is not None:
            clip_b, seq_b = self._forward_encoder(self.secondary_encoder, x)
            if clip_b.shape != clip_a.shape:
                raise ValueError(
                    f"Clip embeddings shape mismatch between encoders: {clip_a.shape} vs {clip_b.shape}"
                )
            if seq_b.shape != seq_a.shape:
                raise ValueError(
                    f"Sequence embeddings shape mismatch between encoders: {seq_a.shape} vs {seq_b.shape}"
                )
            clip_streams.append(clip_b)
            seq_streams.append(seq_b)
        return self.fusion(
            clip_embeddings=clip_streams,
            sequence_embeddings=seq_streams,
            return_sequence=return_sequence,
        )
