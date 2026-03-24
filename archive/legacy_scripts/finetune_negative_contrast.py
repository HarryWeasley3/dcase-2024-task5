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


def build_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--init-ckpt", required=True)
    parser.add_argument("--out-ckpt", required=True)
    parser.add_argument("--max-epochs", type=int, default=23)
    parser.add_argument("--limit-train-batches", type=int, default=100)
    parser.add_argument("--limit-val-batches", type=int, default=20)
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--no-persistent-workers", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--name", default="pb_neg_contrast_ft")
    return parser


def main():
    args = build_argparser().parse_args()
    seed_everything(args.seed, workers=True)

    cfg = load_config(args.config)
    cfg.name = args.name
    cfg.train = True
    cfg.test = False
    cfg.seed = int(args.seed)
    cfg.train_param.negative_train_contrast = True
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

    trainer.fit(model=model, datamodule=datamodule, ckpt_path=args.init_ckpt)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_ckpt)), exist_ok=True)
    trainer.save_checkpoint(args.out_ckpt)

    summary = {
        "config": os.path.abspath(args.config),
        "init_ckpt": os.path.abspath(args.init_ckpt),
        "out_ckpt": os.path.abspath(args.out_ckpt),
        "negative_train_contrast": True,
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
