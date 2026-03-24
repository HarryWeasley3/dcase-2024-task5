import os
from typing import List

import hydra
from omegaconf import DictConfig
from pytorch_lightning import (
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


def test(config: DictConfig):

    """Contains minimal example of the testing pipeline. Evaluates given checkpoint on a testset.

    Args:
        config (DictConfig): Configuration composed by Hydra.

    Returns:
        None
    """

    # Set seed for random number generators in pytorch, numpy and python.random
    if config.get("seed"):
        seed_everything(config.seed, workers=True)
    assert_frozen_base_constraints(config)

    # Convert relative ckpt path to absolute path if necessary
    if not os.path.isabs(config.ckpt_path):
        config.ckpt_path = os.path.join(
            hydra.utils.get_original_cwd(), config.ckpt_path
        )

    # Init lightning datamodule
    log.info(f"Instantiating datamodule <{config.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(config.datamodule)
    _log_eval_baseline(config, prefix="Canonical frozen")

    # Init lightning model
    log.info(f"Instantiating model <{config.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(config.model)

    # Init lightning loggers
    logger: List[LightningLoggerBase] = []
    if "logger" in config:
        for _, lg_conf in config.logger.items():
            if "_target_" in lg_conf:
                log.info(f"Instantiating logger <{lg_conf._target_}>")
                logger.append(hydra.utils.instantiate(lg_conf))

    # Init lightning trainer
    log.info(f"Instantiating trainer <{config.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(config.trainer, logger=logger)

    # Log hyperparameters (guard when no logger is configured)
    if trainer.logger is not None:
        trainer.logger.log_hyperparams(
            {
                "name": config.name,
                "ckpt_path": config.ckpt_path,
                "feature_type": config.features.feature_types,
                "seed": config.seed,
            }
        )

    log.info("Starting testing!")
    trainer.test(model=model, datamodule=datamodule, ckpt_path=config.ckpt_path)
