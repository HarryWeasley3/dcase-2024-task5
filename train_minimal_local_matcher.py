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
    parser.add_argument("--max-epochs", type=int, default=6)
    parser.add_argument("--limit-train-batches", type=int, default=120)
    parser.add_argument("--limit-val-batches", type=int, default=10)
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--no-persistent-workers", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--name", default="pb_minimal_local_matcher_ft")
    parser.add_argument("--local-topk", type=int, default=4)
    parser.add_argument("--local-rank", type=int, default=64)
    parser.add_argument("--local-loss-weight", type=float, default=1.0)
    parser.add_argument("--use-query-bg-negative", action="store_true")
    parser.add_argument("--use-negative-banks-eval", action="store_true")
    parser.add_argument("--local-negative-bank-segments", type=int, default=32)
    parser.add_argument("--sequence-context-sec", type=float, default=2.0)
    parser.add_argument("--sequence-context-mode", default="duration_aware_short")
    parser.add_argument("--sequence-short-context-scale", type=float, default=4.0)
    parser.add_argument("--sequence-min-raw-context-sec", type=float, default=0.16)
    parser.add_argument("--sequence-max-raw-context-sec", type=float, default=2.0)
    parser.add_argument("--sequence-min-background-sec", type=float, default=0.08)
    return parser.parse_args()


def load_checkpoint_allow_local_matcher(model, ckpt_path: str):
    state = torch.load(ckpt_path, map_location="cpu")
    state_dict = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    bad_missing = [k for k in missing if not (k.startswith("local_matcher.") or k.startswith("frame_ref_scorer."))]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Checkpoint load mismatch. bad_missing={bad_missing}, unexpected={list(unexpected)}"
        )


def apply_local_matcher_only_scope(model):
    for param in model.parameters():
        param.requires_grad = False

    trainable_names = []
    for name, param in model.local_matcher.named_parameters(prefix="local_matcher"):
        param.requires_grad = True
        trainable_names.append(name)

    trainable_params = int(sum(param.numel() for param in model.parameters() if param.requires_grad))
    matcher_params = int(sum(param.numel() for param in model.local_matcher.parameters() if param.requires_grad))
    return {
        "scope": "local_matcher_only",
        "trainable_param_count": trainable_params,
        "local_matcher_param_count": matcher_params,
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
    cfg.train_param.sequence_event_loss = False
    cfg.train_param.local_matcher_train_enabled = True
    cfg.train_param.local_matcher_topk = int(args.local_topk)
    cfg.train_param.local_matcher_rank = int(args.local_rank)
    cfg.train_param.local_matcher_loss_weight = float(args.local_loss_weight)
    cfg.train_param.local_matcher_use_query_bg_negative = bool(args.use_query_bg_negative)
    cfg.train_param.sequence_event_context_sec = float(args.sequence_context_sec)
    cfg.train_param.sequence_event_context_mode = str(args.sequence_context_mode)
    cfg.train_param.sequence_event_short_context_scale = float(args.sequence_short_context_scale)
    cfg.train_param.sequence_event_min_raw_context_sec = float(args.sequence_min_raw_context_sec)
    cfg.train_param.sequence_event_max_raw_context_sec = float(args.sequence_max_raw_context_sec)
    cfg.train_param.sequence_event_min_background_sec = float(args.sequence_min_background_sec)
    cfg.eval_param.local_matcher_enabled = True
    cfg.eval_param.local_matcher_topk = int(args.local_topk)
    cfg.eval_param.local_matcher_use_negative_banks = bool(args.use_negative_banks_eval)
    cfg.eval_param.local_matcher_negative_bank_segments = int(args.local_negative_bank_segments)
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
    load_checkpoint_allow_local_matcher(model, args.init_ckpt)
    scope_info = apply_local_matcher_only_scope(model)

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
        "scope_info": scope_info,
        "local_matcher_train_enabled": True,
        "local_matcher_topk": int(args.local_topk),
        "local_matcher_rank": int(args.local_rank),
        "local_matcher_loss_weight": float(args.local_loss_weight),
        "local_matcher_use_query_bg_negative": bool(args.use_query_bg_negative),
        "local_matcher_use_negative_banks_eval": bool(args.use_negative_banks_eval),
        "local_matcher_negative_bank_segments": int(args.local_negative_bank_segments),
        "sequence_event_context_sec": float(args.sequence_context_sec),
        "sequence_event_context_mode": str(args.sequence_context_mode),
        "sequence_event_short_context_scale": float(args.sequence_short_context_scale),
        "sequence_event_min_raw_context_sec": float(args.sequence_min_raw_context_sec),
        "sequence_event_max_raw_context_sec": float(args.sequence_max_raw_context_sec),
        "sequence_event_min_background_sec": float(args.sequence_min_background_sec),
        "max_epochs": int(args.max_epochs),
        "limit_train_batches": int(args.limit_train_batches),
        "limit_val_batches": int(args.limit_val_batches),
        "query_batch_size": int(args.query_batch_size),
        "num_workers": int(args.num_workers),
        "pin_memory": bool(args.pin_memory),
        "persistent_workers": bool(cfg.datamodule.persistent_workers),
    }
    summary_path = os.path.splitext(os.path.abspath(args.out_ckpt))[0] + ".json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
