import os
from typing import List, Optional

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
