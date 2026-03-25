from typing import Sequence, Tuple

import torch
from torch import nn


class ConvBlock(nn.Module):
    """Simple Conv-BN-ReLU-MaxPool block used in the no-pretrain CRNN baseline."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_size: Tuple[int, int] = (1, 2),
        dropout: float = 0.0,
    ):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_size, stride=pool_size),
        ]
        if float(dropout) > 0.0:
            layers.append(nn.Dropout2d(p=float(dropout)))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CRNNEncoder(nn.Module):
    """Standard SED-style CRNN encoder: 5 convolution blocks + 2-layer BiGRU."""

    def __init__(
        self,
        embedding_dim: int = 2048,
        n_mels: int = 128,
        conv_channels: Sequence[int] = (64, 64, 128, 128, 256),
        conv_dropout: float = 0.1,
        gru_hidden_size: int = 256,
        gru_num_layers: int = 2,
        gru_dropout: float = 0.1,
    ):
        super().__init__()
        # No-pretrain CRNN should train end-to-end with the main learning rate.
        self.uses_backbone_lr = False
        channels = [1] + [int(c) for c in conv_channels]
        if len(channels) != 6:
            raise ValueError(
                "CRNNEncoder expects exactly 5 convolution blocks. "
                f"Received conv_channels={tuple(conv_channels)}"
            )

        blocks = []
        for idx in range(5):
            blocks.append(
                ConvBlock(
                    in_channels=channels[idx],
                    out_channels=channels[idx + 1],
                    pool_size=(1, 2),
                    dropout=conv_dropout,
                )
            )
        self.backbone = nn.Sequential(*blocks)

        freq_reduction = 2 ** 5
        if int(n_mels) % freq_reduction != 0:
            raise ValueError(
                f"n_mels={n_mels} must be divisible by {freq_reduction} for 5 frequency-pooling blocks."
            )
        rnn_input_dim = int(conv_channels[-1]) * (int(n_mels) // freq_reduction)
        self.gru = nn.GRU(
            input_size=rnn_input_dim,
            hidden_size=int(gru_hidden_size),
            num_layers=int(gru_num_layers),
            batch_first=True,
            dropout=float(gru_dropout) if int(gru_num_layers) > 1 else 0.0,
            bidirectional=True,
        )
        self.time_pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(int(gru_hidden_size) * 2, int(embedding_dim))

    def forward(self, x: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(
                f"Expected input of shape (batch, time, n_mels), got {tuple(x.shape)}"
            )

        feats = self.backbone(x.unsqueeze(1))
        batch, channels, steps, freq_bins = feats.shape
        feats = feats.permute(0, 2, 1, 3).reshape(batch, steps, channels * freq_bins)
        seq, _ = self.gru(feats)
        seq = self.proj(seq)

        if return_sequence:
            return seq

        clip = self.time_pool(seq.transpose(1, 2)).squeeze(-1)
        return clip

    def get_token_time_stride_sec(self, hop_mel: float, sr: float) -> float:
        # Convolution blocks preserve the time axis, so each output step still maps
        # to one input feature frame.
        return float(hop_mel) / float(sr)
