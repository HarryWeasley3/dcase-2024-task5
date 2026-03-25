import os
import re
from typing import List, Optional
from datetime import datetime

import hydra
import torch
from omegaconf import DictConfig
from pytorch_lightning import (
    Callback,
    LightningDataModule,
    LightningModule,
    Trainer,
    seed_everything,
)
from pytorch_lightning.loggers import LightningLoggerBase

from src import utils
from src.utils.frozen_baseline import assert_frozen_base_constraints

log = utils.get_logger(__name__)


def _log_eval_baseline(config, prefix):
    eval_cfg = config.eval_param
    log.info(
        "%s eval baseline: query_selection=%s, timeline_mode=%s, overlap_aggregation=%s, "
        "query_batch_size=%s, low/high=%.2f/%.2f, peak_filtering=%s, median_filter_size=%s, "
        "min_event_duration=%.3f, postproc=%s(%.2f)",
        prefix,
        getattr(eval_cfg, "query_selection_mode", "<missing>"),
        getattr(eval_cfg, "timeline_mode", "<missing>"),
        getattr(eval_cfg, "overlap_aggregation", "<missing>"),
        getattr(eval_cfg, "query_batch_size", "<missing>"),
        float(getattr(eval_cfg, "low_threshold", 0.0)),
        float(getattr(eval_cfg, "high_threshold", 0.0)),
        getattr(eval_cfg, "peak_filtering_enabled", "<missing>"),
        getattr(eval_cfg, "median_filter_size", "<missing>"),
        float(getattr(eval_cfg, "min_event_duration", 0.0)),
        getattr(eval_cfg, "postproc_mode", "<missing>"),
        float(getattr(eval_cfg, "postproc_param", 0.0)),
    )


def _count_parameters(module):
    total = sum(param.numel() for param in module.parameters())
    trainable = sum(param.numel() for param in module.parameters() if param.requires_grad)
    return int(total), int(trainable)


def _module_path(module):
    return f"{module.__class__.__module__}.{module.__class__.__name__}"


def _sanitize_name(name: str) -> str:
    normalized = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower())
    normalized = normalized.strip("_")
    return normalized or "none"


def _infer_encoder_name(module, cfg_node) -> str:
    if cfg_node is None:
        if module is None:
            return "none"
        class_name = module.__class__.__name__
        if class_name.endswith("Encoder"):
            class_name = class_name[: -len("Encoder")]
        return _sanitize_name(class_name)

    target = str(getattr(cfg_node, "_target_", ""))
    target_name = target.split(".")[-1]
    checkpoint_path = str(getattr(cfg_node, "checkpoint_path", "") or "")
    timm_model_name = str(getattr(cfg_node, "timm_model_name", "") or "")
    hint = f"{checkpoint_path} {timm_model_name}".lower()

    if target_name == "SSLEncoder":
        if "wavlm" in hint:
            return "wavlm"
        if "beats" in hint:
            return "beats"
        return "ssl"
    if target_name.endswith("Encoder"):
        target_name = target_name[: -len("Encoder")]
    return _sanitize_name(target_name)


def _configure_checkpoint_naming(trainer, model, config):
    checkpoint_callback = getattr(trainer, "checkpoint_callback", None)
    if checkpoint_callback is None:
        return

    net = getattr(model, "net", None)
    primary_encoder = getattr(net, "primary_encoder", net)
    secondary_encoder = getattr(net, "secondary_encoder", None) if net is not None else None
    frozen_variable = getattr(config, "frozen_variable", None)
    encoder_cfg = getattr(frozen_variable, "encoder", None) if frozen_variable is not None else None
    primary_cfg = getattr(encoder_cfg, "primary", None) if encoder_cfg is not None else None
    secondary_cfg = getattr(encoder_cfg, "secondary", None) if encoder_cfg is not None else None

    primary_name = _infer_encoder_name(primary_encoder, primary_cfg)
    secondary_name = _infer_encoder_name(secondary_encoder, secondary_cfg)
    date_tag = datetime.now().strftime("%Y-%m-%d")
    prefix = f"{primary_name}_{secondary_name}_{date_tag}"
    checkpoint_callback.filename = (
        f"{prefix}_epoch_{{epoch:03d}}_val_acc_{{val/acc:.2f}}"
    )
    if hasattr(checkpoint_callback, "CHECKPOINT_NAME_LAST"):
        checkpoint_callback.CHECKPOINT_NAME_LAST = f"{prefix}_last"
    log.info("Checkpoint filename pattern: %s", checkpoint_callback.filename)


def _log_encoder_setup(model, config):
    net = getattr(model, "net", None)
    primary_encoder = getattr(net, "primary_encoder", net)
    secondary_encoder = getattr(net, "secondary_encoder", None) if net is not None else None
    primary_total, primary_trainable = _count_parameters(primary_encoder)

    log.info(
        "Primary encoder: %s | total_params=%d | trainable_params=%d",
        _module_path(primary_encoder),
        primary_total,
        primary_trainable,
    )
    log.info(
        "Secondary encoder enabled: %s",
        "yes" if secondary_encoder is not None else "no",
    )

    backbone_lr = getattr(config.train_param, "backbone_lr", config.train_param.lr_rate)
    main_lr = float(config.train_param.lr_rate)
    backbone_trainable = 0
    head_trainable = 0
    is_backbone_name = getattr(model, "_is_backbone_parameter_name", None)
    crnn_main_group = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if callable(is_backbone_name) and is_backbone_name(name):
            backbone_trainable += int(param.numel())
        else:
            head_trainable += int(param.numel())
            if name.startswith("net.primary_encoder."):
                crnn_main_group += int(param.numel())
    log.info(
        "Planned optimizer groups: backbone(lr=%.6g, trainable_params=%d) | head(lr=%.6g, trainable_params=%d)",
        float(backbone_lr),
        backbone_trainable,
        main_lr,
        head_trainable,
    )

    if primary_encoder.__class__.__name__ == "CRNNEncoder":
        log.info(
            "CRNNEncoder trainable: %s",
            "yes" if primary_trainable > 0 else "no",
        )
        log.info(
            "CRNN main-lr group: %s | params_in_main_group=%d | main_lr=%.6g",
            "yes" if crnn_main_group > 0 else "no",
            crnn_main_group,
            main_lr,
        )
        seg_len_sec = float(getattr(config.train_param, "seg_len", 0.2))
        sr = int(getattr(config.features, "sr", 16000))
        hop_mel = int(getattr(config.features, "hop_mel", 160))
        n_mels = int(getattr(config.features, "n_mels", 128))
        num_frames = max(1, int(round(seg_len_sec * sr / hop_mel)))
        dummy = torch.zeros(1, num_frames, n_mels, dtype=torch.float32)
        with torch.no_grad():
            seq = primary_encoder(dummy, return_sequence=True)
        compression = float(seq.shape[1]) / float(dummy.shape[1])
        log.info(
            "CRNN sanity forward: input_shape=%s | sequence_shape=%s | time_compression=%.3f",
            tuple(dummy.shape),
            tuple(seq.shape),
            compression,
        )


def train(config):

    """Contains the training pipeline. Can additionally evaluate model on a testset, using best
    weights achieved during training.

    Args:
        config (DictConfig): Configuration composed by Hydra.

    Returns:
        Optional[float]: Metric score for hyperparameter optimization.
    """

    # Set seed for random number generators in pytorch, numpy and python.random
    if config.get("seed"):
        seed_everything(config.seed, workers=True)
    assert_frozen_base_constraints(config)

    # Convert relative ckpt path to absolute path if necessary
    ckpt_path = config.trainer.get("resume_from_checkpoint")
    if ckpt_path and not os.path.isabs(ckpt_path):
        config.trainer.resume_from_checkpoint = os.path.join(
            hydra.utils.get_original_cwd(), ckpt_path
        )

    # Init lightning datamodule
    log.info(f"Instantiating datamodule <{config.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(config.datamodule)
    _log_eval_baseline(config, prefix="Canonical frozen")

    # Init lightning model
    log.info(f"Instantiating model <{config.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(config.model)

    load_weight_from = config.train_param.get("load_weight_from")
    if load_weight_from:
        if not os.path.isabs(load_weight_from):
            load_weight_from = os.path.join(
                hydra.utils.get_original_cwd(), load_weight_from
            )
        checkpoint = torch.load(load_weight_from, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict(state_dict, strict=True)
        print("Reload model weights from %s." % load_weight_from)

    _log_encoder_setup(model, config)

    # Init lightning callbacks
    callbacks: List[Callback] = []
    if "callbacks" in config:
        for _, cb_conf in config.callbacks.items():
            if "_target_" in cb_conf:
                log.info(f"Instantiating callback <{cb_conf._target_}>")
                callbacks.append(hydra.utils.instantiate(cb_conf))

    # Init lightning loggers
    logger: List[LightningLoggerBase] = []
    if "logger" in config:
        for _, lg_conf in config.logger.items():
            if "_target_" in lg_conf:
                log.info(f"Instantiating logger <{lg_conf._target_}>")
                logger.append(hydra.utils.instantiate(lg_conf))

    # Init lightning trainer
    log.info(f"Instantiating trainer <{config.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(
        config.trainer, callbacks=callbacks, logger=logger, _convert_="partial"
    )
    _configure_checkpoint_naming(trainer, model, config)

    # Send some parameters from config to all lightning loggers
    log.info("Logging hyperparameters!")
    utils.log_hyperparameters(
        config=config,
        model=model,
        datamodule=datamodule,
        trainer=trainer,
        callbacks=callbacks,
        logger=logger,
    )
    # Train the model
    if config.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule)

    # Get metric score for hyperparameter optimization
    optimized_metric = config.get("optimized_metric")
    if optimized_metric and optimized_metric not in trainer.callback_metrics:
        raise Exception(
            "Metric for hyperparameter optimization not found! "
            "Make sure the `optimized_metric` in `hparams_search` config is correct!"
        )
    score = trainer.callback_metrics.get(optimized_metric)

    # Test the model
    if config.get("test"):
        ckpt_path = None
        if config.get("train"):
            checkpoint_callback = getattr(trainer, "checkpoint_callback", None)
            best_model_path = getattr(checkpoint_callback, "best_model_path", "")
            if best_model_path:
                ckpt_path = best_model_path
            else:
                log.warning(
                    "Best checkpoint not found after training; testing will use current in-memory weights."
                )
        if not config.get("train") or config.trainer.get("fast_dev_run"):
            ckpt_path = None
        log.info(
            "Starting testing with checkpoint: %s",
            ckpt_path if ckpt_path is not None else "<current weights>",
        )
        trainer.test(
            model=model, datamodule=datamodule, ckpt_path=ckpt_path, verbose=False
        )

    # Make sure everything closed properly
    log.info("Finalizing!")
    utils.finish(
        config=config,
        model=model,
        datamodule=datamodule,
        trainer=trainer,
        callbacks=callbacks,
        logger=logger,
    )

    # Print path to best checkpoint
    if not config.trainer.get("fast_dev_run") and config.get("train"):
        log.info(f"Best model ckpt at {trainer.checkpoint_callback.best_model_path}")

    # Return metric score for hyperparameter optimization
    return score
