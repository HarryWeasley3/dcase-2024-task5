import argparse
import json
import os

os.environ.setdefault("NUMBA_DISABLE_CACHING", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("WANDB_CONSOLE", "off")
os.environ.setdefault("WANDB_MODE", "disabled")

import hydra
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pytorch_lightning import Trainer, seed_everything


def load_config(config_path: str):
    config_dir = os.path.abspath(os.path.dirname(config_path))
    config_name = os.path.splitext(os.path.basename(config_path))[0]
    with initialize_config_dir(config_dir=config_dir):
        cfg = compose(config_name=config_name)
    cfg.original_work_dir = os.getcwd()
    return cfg


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--init-ckpt", required=True)
    parser.add_argument("--out-ckpt", required=True)
    parser.add_argument("--train-scope", choices=["proj_only", "proj_last1", "proj_last2"], required=True)
    parser.add_argument("--max-epochs", type=int, default=6)
    parser.add_argument("--limit-train-batches", type=int, default=80)
    parser.add_argument("--limit-val-batches", type=int, default=5)
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--no-persistent-workers", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--name", default="pb_plasticity_scope_ft")
    parser.add_argument("--sequence-context-sec", type=float, default=2.0)
    parser.add_argument("--sequence-margin", type=float, default=0.2)
    parser.add_argument("--sequence-loss-weight", type=float, default=0.1)
    parser.add_argument("--sequence-context-mode", default="duration_aware_short")
    parser.add_argument("--sequence-short-context-scale", type=float, default=4.0)
    parser.add_argument("--sequence-min-raw-context-sec", type=float, default=0.16)
    parser.add_argument("--sequence-max-raw-context-sec", type=float, default=2.0)
    parser.add_argument("--sequence-min-background-sec", type=float, default=0.08)
    parser.add_argument("--sequence-loss-variant", default="coupled_mean")
    parser.add_argument("--sequence-normalize-embeddings", action="store_true")
    parser.add_argument("--sequence-bg-strategy", default="hard_topk_proto_gtlike")
    parser.add_argument("--sequence-hard-bg-topk-ratio", type=float, default=0.25)
    parser.add_argument("--sequence-hard-bg-min-weight", type=float, default=0.5)
    parser.add_argument("--sequence-bg-aggregation", default="selector_softmax")
    parser.add_argument("--sequence-bg-softmax-temperature", type=float, default=1.0)
    parser.add_argument("--sequence-tail-topk-ratio", type=float, default=0.5)
    parser.add_argument("--backbone-lr-override", type=float, default=None)
    return parser.parse_args()


def apply_train_scope(model, scope: str):
    for param in model.parameters():
        param.requires_grad = False

    trainable_names = []

    proj = getattr(model.net, "proj", None)
    if proj is None:
        raise RuntimeError("model.net.proj not found")
    for name, param in proj.named_parameters(prefix="net.proj"):
        param.requires_grad = True
        trainable_names.append(name)

    if scope == "proj_only":
        pass
    else:
        n_layers = 1 if scope == "proj_last1" else 2
        backbone = getattr(model.net, "backbone", None)
        encoder = getattr(backbone, "encoder", None)
        if encoder is None or not hasattr(encoder, "layers"):
            raise RuntimeError("Backbone encoder layers not available for scoped unfreeze")
        layers = list(encoder.layers)
        for layer_idx, layer in enumerate(layers[-int(n_layers):], start=len(layers) - int(n_layers)):
            for name, param in layer.named_parameters(prefix=f"net.backbone.encoder.layers.{layer_idx}"):
                param.requires_grad = True
                trainable_names.append(name)
        enc_ln = getattr(encoder, "layer_norm", None)
        if enc_ln is not None:
            for name, param in enc_ln.named_parameters(prefix="net.backbone.encoder.layer_norm"):
                param.requires_grad = True
                trainable_names.append(name)
        input_ln = getattr(backbone, "layer_norm", None)
        if input_ln is not None:
            for name, param in input_ln.named_parameters(prefix="net.backbone.layer_norm"):
                param.requires_grad = True
                trainable_names.append(name)

    trainable_params = int(sum(param.numel() for param in model.parameters() if param.requires_grad))
    backbone_trainable = int(sum(param.numel() for name, param in model.net.backbone.named_parameters() if param.requires_grad)) if hasattr(model.net, "backbone") else 0
    proj_trainable = int(sum(param.numel() for param in model.net.proj.parameters() if param.requires_grad))
    return {
        "scope": str(scope),
        "trainable_param_count": trainable_params,
        "backbone_trainable_param_count": backbone_trainable,
        "proj_trainable_param_count": proj_trainable,
        "trainable_names_preview": trainable_names[:20],
    }


def main():
    args = parse_args()
    seed_everything(args.seed, workers=True)

    cfg = load_config(args.config)
    OmegaConf.set_struct(cfg, False)
    cfg.name = args.name
    cfg.train = True
    cfg.test = False
    cfg.seed = int(args.seed)
    cfg.train_param.negative_train_contrast = False
    cfg.train_param.sequence_event_loss = True
    cfg.train_param.sequence_event_context_sec = float(args.sequence_context_sec)
    cfg.train_param.sequence_event_margin = float(args.sequence_margin)
    cfg.train_param.sequence_event_loss_weight = float(args.sequence_loss_weight)
    cfg.train_param.sequence_event_context_mode = str(args.sequence_context_mode)
    cfg.train_param.sequence_event_short_context_scale = float(args.sequence_short_context_scale)
    cfg.train_param.sequence_event_min_raw_context_sec = float(args.sequence_min_raw_context_sec)
    cfg.train_param.sequence_event_max_raw_context_sec = float(args.sequence_max_raw_context_sec)
    cfg.train_param.sequence_event_min_background_sec = float(args.sequence_min_background_sec)
    cfg.train_param.sequence_event_loss_variant = str(args.sequence_loss_variant)
    cfg.train_param.sequence_event_normalize_embeddings = bool(args.sequence_normalize_embeddings)
    cfg.train_param.sequence_event_bg_strategy = str(args.sequence_bg_strategy)
    cfg.train_param.sequence_event_hard_bg_topk_ratio = float(args.sequence_hard_bg_topk_ratio)
    cfg.train_param.sequence_event_hard_bg_min_weight = float(args.sequence_hard_bg_min_weight)
    cfg.train_param.sequence_event_bg_aggregation = str(args.sequence_bg_aggregation)
    cfg.train_param.sequence_event_bg_softmax_temperature = float(args.sequence_bg_softmax_temperature)
    cfg.train_param.sequence_event_tail_topk_ratio = float(args.sequence_tail_topk_ratio)
    if args.backbone_lr_override is not None:
        cfg.train_param.backbone_lr = float(args.backbone_lr_override)
    cfg.eval_param.query_batch_size = int(args.query_batch_size)
    cfg.datamodule.num_workers = int(args.num_workers)
    cfg.datamodule.pin_memory = bool(args.pin_memory)
    cfg.datamodule.persistent_workers = not bool(args.no_persistent_workers) and int(args.num_workers) > 0

    if args.device == "cpu":
        trainer_kwargs = {"gpus": 0}
    else:
        trainer_kwargs = {"gpus": 1}

    datamodule = hydra.utils.instantiate(cfg.datamodule)
    model = hydra.utils.instantiate(cfg.model)
    state = torch.load(args.init_ckpt, map_location="cpu")
    state_dict = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    model.load_state_dict(state_dict, strict=True)
    scope_info = apply_train_scope(model, args.train_scope)

    trainer = Trainer(
        max_epochs=int(args.max_epochs),
        limit_train_batches=int(args.limit_train_batches),
        limit_val_batches=int(args.limit_val_batches),
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        deterministic=True,
        **trainer_kwargs,
    )

    trainer.fit(model=model, datamodule=datamodule)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_ckpt)), exist_ok=True)
    trainer.save_checkpoint(args.out_ckpt)

    summary = {
        "config": os.path.abspath(args.config),
        "init_ckpt": os.path.abspath(args.init_ckpt),
        "out_ckpt": os.path.abspath(args.out_ckpt),
        "train_scope": str(args.train_scope),
        "sequence_event_loss": True,
        "sequence_event_context_sec": float(args.sequence_context_sec),
        "sequence_event_margin": float(args.sequence_margin),
        "sequence_event_loss_weight": float(args.sequence_loss_weight),
        "sequence_event_context_mode": str(args.sequence_context_mode),
        "sequence_event_short_context_scale": float(args.sequence_short_context_scale),
        "sequence_event_min_raw_context_sec": float(args.sequence_min_raw_context_sec),
        "sequence_event_max_raw_context_sec": float(args.sequence_max_raw_context_sec),
        "sequence_event_min_background_sec": float(args.sequence_min_background_sec),
        "sequence_event_loss_variant": str(args.sequence_loss_variant),
        "sequence_event_normalize_embeddings": bool(args.sequence_normalize_embeddings),
        "sequence_event_bg_strategy": str(args.sequence_bg_strategy),
        "sequence_event_hard_bg_topk_ratio": float(args.sequence_hard_bg_topk_ratio),
        "sequence_event_hard_bg_min_weight": float(args.sequence_hard_bg_min_weight),
        "sequence_event_bg_aggregation": str(args.sequence_bg_aggregation),
        "sequence_event_bg_softmax_temperature": float(args.sequence_bg_softmax_temperature),
        "sequence_event_tail_topk_ratio": float(args.sequence_tail_topk_ratio),
        "backbone_lr": float(cfg.train_param.backbone_lr),
        "max_epochs": int(args.max_epochs),
        "limit_train_batches": int(args.limit_train_batches),
        "limit_val_batches": int(args.limit_val_batches),
        "query_batch_size": int(args.query_batch_size),
        "num_workers": int(args.num_workers),
        "pin_memory": bool(args.pin_memory),
        "persistent_workers": bool(cfg.datamodule.persistent_workers),
        "scope_info": scope_info,
    }
    summary_path = os.path.splitext(os.path.abspath(args.out_ckpt))[0] + ".json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
