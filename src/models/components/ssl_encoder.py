import torch
from torch import nn
from typing import Optional


class SSLBEATsEncoder(nn.Module):
    """
    Encoder that wraps a pre-trained BEATs backbone (beats_iter3_plus_as2m)
    and adapts it to the Prototypical Network interface used in this repo.

    Expected input: log-Mel spectrograms with shape (batch, time, n_mels),
    single-channel (in_chans = 1).

    Pipeline:
        1. Load BEATs backbone (frozen by default).
        2. Extract frame-level features of dim `backbone_dim` (typically 768).
        3. Temporal aggregation via AdaptiveAvgPool1d over the time axis.
        4. Project to clip-level embedding of size `embedding_dim` (2048).
    """

    def __init__(
        self,
        embedding_dim: int = 2048,
        backbone_dim: int = 768,
        train_backbone: bool = False,
        unfreeze_last_n_blocks: int = 0,
        unfreeze_layer_norm: bool = True,
        use_timm: bool = False,
        timm_model_name: str = "beats_iter3_plus_as2m",
        checkpoint_path: Optional[str] = None,
    ):
        """
        Args:
            embedding_dim: target clip-level embedding dimension (baseline: 2048).
            backbone_dim: BEATs hidden size (default 768 for beats_iter3_plus_as2m).
            train_backbone: if False (default), freeze all backbone weights.
            unfreeze_last_n_blocks: if > 0, unfreeze the last N transformer blocks
                inside the BEATs encoder while keeping lower layers frozen.
            unfreeze_layer_norm: if True, also unfreeze encoder LayerNorm modules
                (and input layer_norm when available).
            use_timm: if True, try to load BEATs from timm.
            timm_model_name: name passed to timm.create_model when use_timm=True.
            checkpoint_path: local path to a BEATs checkpoint (.pt). If provided,
                this takes precedence and loads the official BEATs model via
                BEATsConfig / BEATs classes (you must place BEATs.py locally).
        """
        super().__init__()
        # Pretrained SSL encoders keep the existing lower backbone learning rate behavior.
        self.uses_backbone_lr = True

        # 1) Load backbone.
        #    Priority:
        #      a) If checkpoint_path is given: load official BEATs from local file.
        #      b) Else if use_timm: try timm BEATs (requires external registration).
        #      c) Else: use a lightweight CNN encoder so that the project can run
        #         without any external BEATs code.
        if checkpoint_path is not None:
            # Official BEATs style loading from a local checkpoint.
            # Requires:
            #   src/models/components/beats/BEATs.py
            #   src/models/components/beats/backbone.py
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            from src.models.components.beats.BEATs import BEATs, BEATsConfig
            cfg = BEATsConfig(ckpt["cfg"])
            self.backbone = BEATs(cfg)
            self.backbone.load_state_dict(ckpt["model"])
            self._expects_b_t_f = True  # BEATs works on (B, T) waveforms internally
        elif use_timm:
            # timm interface – make sure we force in_chans=1 for single-channel Mel.
            try:
                import timm
            except ImportError as e:
                raise ImportError(
                    "timm is not installed but use_timm=True was specified. "
                    "Install timm or set use_timm=False to use the built-in CNN encoder."
                ) from e

            self.backbone = timm.create_model(
                timm_model_name,
                pretrained=True,
                in_chans=1,
            )
            self._expects_b_t_f = True
        else:
            # Fallback: simple 1D CNN over time on log-Mel features.
            # Input: (B, T, F) -> permute to (B, F, T) for Conv1d.
            self.backbone = nn.Sequential(
                nn.Conv1d(in_channels=128, out_channels=backbone_dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(backbone_dim),
                nn.ReLU(inplace=True),
            )
            self._expects_b_t_f = False

        # 2) Freeze backbone weights by default to avoid overfitting on few-shot data.
        for p in self.backbone.parameters():
            p.requires_grad = train_backbone

        # 2.1) Optional partial fine-tuning of the last N transformer blocks.
        if (not train_backbone) and unfreeze_last_n_blocks > 0:
            if hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layers"):
                layers = self.backbone.encoder.layers
                n_layers = min(unfreeze_last_n_blocks, len(layers))
                for layer in layers[-n_layers:]:
                    for p in layer.parameters():
                        p.requires_grad = True
                if unfreeze_layer_norm:
                    enc_ln = getattr(self.backbone.encoder, "layer_norm", None)
                    if enc_ln is not None:
                        for p in enc_ln.parameters():
                            p.requires_grad = True
                    in_ln = getattr(self.backbone, "layer_norm", None)
                    if in_ln is not None:
                        for p in in_ln.parameters():
                            p.requires_grad = True

        # 3) Temporal pooling and projection to baseline embedding_dim.
        #    We pool over the time dimension (sequence length).
        self.time_pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(backbone_dim, embedding_dim)

    def forward(self, x: torch.Tensor, return_sequence: bool = False):
        """
        Args:
            x: log-Mel spectrograms with shape (batch, time, n_mels).
            return_sequence: if True, return time-series features (B, T, D)
                without temporal pooling; otherwise return clip-level embeddings.

        Returns:
            Clip-level embeddings of shape (batch, embedding_dim), or
            time-series features of shape (batch, T, D) when return_sequence=True.
        """
        # Ensure 3D input: (B, T, F). Baseline datamodule already produces this.
        if x.dim() != 3:
            raise ValueError(
                f"Expected input of shape (batch, time, n_mels), got {x.shape}"
            )

        # Case 1: official BEATs backbone loaded from checkpoint.
        # We bypass its internal Kaldi fbank extraction and treat our input
        # log-Mel / fbank features (B, T, F) as the fbank tensor directly.
        if hasattr(self.backbone, "patch_embedding") and hasattr(self.backbone, "encoder"):
            if x.dim() != 3:
                raise ValueError(
                    f"Expected input of shape (batch, time, n_mels) for BEATs, got {x.shape}"
                )

            # x is treated as fbank: (B, T, 128)
            fbank = x  # (B, T, F)

            # Mirror BEATs.extract_features from fbank onwards, but without
            # internal Kaldi preprocessing and padding masks.
            fbank = fbank.unsqueeze(1)  # (B, 1, T, F)
            features = self.backbone.patch_embedding(fbank)  # (B, C, T_patch, F_patch)
            b, c, t_patch, f_patch = features.shape
            features = features.reshape(b, c, t_patch * f_patch)
            features = features.transpose(1, 2)  # (B, T_tokens, C)
            features = self.backbone.layer_norm(features)

            if getattr(self.backbone, "post_extract_proj", None) is not None:
                features = self.backbone.post_extract_proj(features)

            x_enc = self.backbone.dropout_input(features)
            x_enc, _ = self.backbone.encoder(x_enc, padding_mask=None)
            # x_enc: (B, T_tokens, D)
            if return_sequence:
                # Tokens are time*freq mixed. Recover (T_patch, F_patch) and
                # pool over frequency to get a pure time sequence.
                x_enc = x_enc.reshape(b, t_patch, f_patch, -1)
                return x_enc.mean(dim=2)  # (B, T_patch, D)

            feats = x_enc.transpose(1, 2)  # (B, D, T_tokens)

        # Case 2: timm or other backbones that work directly on (B, T, F).
        # Case 3: fallback CNN uses Conv1d over time with channels=F.
        elif getattr(self, "_expects_b_t_f", False):
            feats = self.backbone(x)
        else:
            # x: (B, T, F) -> (B, F, T)
            feats = self.backbone(x.transpose(1, 2))

        if return_sequence:
            # Normalize feature layout to (B, T, D) when sequence is requested.
            if feats.dim() == 3:
                if feats.size(1) != x.size(1):  # (B, D, T) -> (B, T, D)
                    return feats.transpose(1, 2)
                return feats
            raise ValueError(
                f"Unexpected output shape {feats.shape} for return_sequence=True"
            )

        # Normalize feature layout to (B, D, T) for pooling.
        if feats.dim() == 3:
            # Possible shapes:
            #   (B, T, D)  -> transpose to (B, D, T)
            #   (B, D, T)  -> keep as is
            if feats.size(1) == x.size(1):  # (B, T, D)
                feats = feats.transpose(1, 2)
        elif feats.dim() == 2:
            # Already clip-level embeddings (B, D) – just project and return.
            return self.proj(feats)
        else:
            raise ValueError(
                f"Unexpected BEATs output shape {feats.shape}; "
                "expected (B, T, D), (B, D, T), or (B, D)."
            )

        # feats: (B, D, T) -> temporal average pooling -> (B, D)
        feats = self.time_pool(feats).squeeze(-1)

        # Final linear projection to baseline embedding dimension.
        emb = self.proj(feats)
        return emb

    def get_token_time_stride_sec(self, hop_mel: float, sr: float) -> float:
        """
        Compute the token time stride in seconds for BEATs feature frames.
        
        【BUG FIX】: The time stride should be based on the feature extraction hop (hop_mel),
        NOT the patch embedding stride. Patch stride is already accounted for in the feature 
        extraction process and should NOT be multiplied again.
        
        Patch stride affects HOW patches are created internally, but prob_final frames are 
        already in the correct time resolution: each frame = hop_mel samples = hop_mel/sr seconds.
        
        Previously: stride_t * hop_mel / sr = 16 * 0.01 = 0.16s (WRONG - off by 16x!)
        Correct: hop_mel / sr = 0.01s (per feature frame)
        """
        # Time stride per feature frame (in seconds) - always based on mel-spectrogram hop
        return float(hop_mel) / float(sr)


class SSLEncoder(SSLBEATsEncoder):
    """Thin alias wrapper to match config naming (`SSLEncoder`)."""

    pass
