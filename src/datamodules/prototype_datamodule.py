from typing import Optional, Tuple

import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import transforms


class PrototypeDataModule(LightningDataModule):
    """Example of LightningDataModule for MNIST dataset.

    A DataModule implements 5 key methods:
        - prepare_data (things to do on 1 GPU/TPU, not on every GPU/TPU in distributed mode)
        - setup (things to do on every accelerator in distributed mode)
        - train_dataloader (the training dataloader)
        - val_dataloader (the validation dataloader(s))
        - test_dataloader (the test dataloader(s))

    This allows you to share a full dataset without explaining how to download,
    split, transform and process the data.

    Read the docs:
        https://pytorch-lightning.readthedocs.io/en/latest/extensions/datamodules.html
    """

    def __init__(
        self,
        data_dir: str = "data/",
        train_param: dict = {},
        eval_param: dict = {},
        path: dict = {},
        features: dict = {},
        train_val_test_split: Tuple[int, int, int] = (55_000, 5_000, 10_000),
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int = 2,
        train_num_workers: Optional[int] = None,
        val_num_workers: Optional[int] = None,
        test_num_workers: Optional[int] = None,
        train_pin_memory: Optional[bool] = None,
        val_pin_memory: Optional[bool] = None,
        test_pin_memory: Optional[bool] = None,
        train_persistent_workers: Optional[bool] = None,
        val_persistent_workers: Optional[bool] = None,
        test_persistent_workers: Optional[bool] = None,
        train_prefetch_factor: Optional[int] = None,
        val_prefetch_factor: Optional[int] = None,
        test_prefetch_factor: Optional[int] = None,
    ):
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        self.save_hyperparameters(logger=False)

        # data transformations
        self.transforms = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        self.dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None
        self.train_loader: Optional[DataLoader] = None
        self.val_loader: Optional[DataLoader] = None
        self.test_loader_instance: Optional[DataLoader] = None
        self.sampler = None
        self.val_sampler = None

    def _stage_key(self, stage: Optional[str]) -> Optional[str]:
        if stage is None:
            return None
        return str(stage).lower()

    def _loader_value(self, split: str, key: str):
        split_value = getattr(self.hparams, f"{split}_{key}", None)
        if split_value is not None:
            return split_value
        return getattr(self.hparams, key)

    def _loader_kwargs(self, split: str):
        num_workers = int(self._loader_value(split, "num_workers"))
        pin_memory = bool(self._loader_value(split, "pin_memory"))
        persistent_workers = bool(self._loader_value(split, "persistent_workers"))
        prefetch_factor = self._loader_value(split, "prefetch_factor")
        kwargs = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
        }
        if num_workers > 0:
            kwargs["persistent_workers"] = persistent_workers
            if prefetch_factor is not None:
                kwargs["prefetch_factor"] = int(prefetch_factor)
        return kwargs

    def setup(self, stage: Optional[str] = None):
        stage_key = self._stage_key(stage)
        if stage_key in (None, "fit", "validate"):
            self._setup_fit()
        if stage_key in (None, "test", "predict"):
            self._setup_test()

    def _setup_fit(self):
        if self.train_loader is not None and self.val_loader is not None:
            return

        """Load data. Set variables: `self.data_train`, `self.data_val`.

        This method is called by lightning when doing `trainer.fit()` and `trainer.test()`,
        so be careful not to execute the random split twice! The `stage` can be used to
        differentiate whether it's called before trainer.fit()` or `trainer.test()`.
        """
        # Import datasets directly to avoid eager side-effects in components/__init__.py
        from src.datamodules.components.identity_sampler import IdentityBatchSampler
        from src.datamodules.components.dynamic_pcen_dataset import (
            PrototypeDynamicArrayDataSet,  # The PCEN training dataset
        )
        from src.datamodules.components.dynamic_pcen_dataset_val import (
            PrototypeDynamicArrayDataSetVal,  # The validation dataset for validation process
        )
        from src.datamodules.components.dynamic_pcen_dataset_first_5 import (
            PrototypeDynamicArrayDataSetWithEval,  # Training with the first 5 validation data
        )

        # Training dataset
        if self.hparams.train_param.use_validation_first_5:
            self.dataset = PrototypeDynamicArrayDataSetWithEval(
                path=self.hparams.path,
                features=self.hparams.features,
                train_param=self.hparams.train_param,
            )
        else:
            self.dataset = PrototypeDynamicArrayDataSet(
                path=self.hparams.path,
                features=self.hparams.features,
                train_param=self.hparams.train_param,
            )
        self.data_train = self.dataset

        self.sampler = IdentityBatchSampler(
            self.hparams.train_param,
            self.dataset.train_eval_class_idxs,
            self.dataset.extra_train_class_idxs,
            batch_size=self.hparams.train_param.n_shot * 2,
            n_episode=int(
                len(self.dataset)
                / (self.hparams.train_param.k_way * self.hparams.train_param.n_shot * 2)
            ),
        )
        self.train_loader = torch.utils.data.DataLoader(
            self.dataset,
            batch_sampler=self.sampler,
            **self._loader_kwargs("train"),
        )

        # Validation dataset
        self.val_dataset = PrototypeDynamicArrayDataSetVal(
            path=self.hparams.path,
            features=self.hparams.features,
            train_param=self.hparams.train_param,
        )
        self.data_val = self.val_dataset
        self.val_sampler = IdentityBatchSampler(
            self.hparams.train_param,
            self.val_dataset.eval_class_idxs,
            [],
            batch_size=self.hparams.train_param.n_shot * 2,
            n_episode=int(
                len(self.val_dataset)
                / (self.hparams.train_param.k_way * self.hparams.train_param.n_shot * 2)
            ),
        )
        self.val_loader = torch.utils.data.DataLoader(
            self.val_dataset,
            batch_sampler=self.val_sampler,
            **self._loader_kwargs("val"),
        )

    def _setup_test(self):
        if self.data_test is not None:
            return

        from src.datamodules.components.test_loader import PrototypeTestSet
        from src.datamodules.components.test_loader_ada_seglen_better_neg_v2 import (
            PrototypeAdaSeglenBetterNegTestSetV2,
        )

        if self.hparams.train_param.adaptive_seg_len:
            self.data_test = PrototypeAdaSeglenBetterNegTestSetV2(
                self.hparams.path,
                self.hparams.features,
                self.hparams.train_param,
                self.hparams.eval_param,
            )
        else:
            self.data_test = PrototypeTestSet(
                self.hparams.path,
                self.hparams.features,
                self.hparams.train_param,
                self.hparams.eval_param,
            )

    def train_dataloader(self):
        self._setup_fit()
        return self.train_loader

    def val_dataloader(self):
        self._setup_fit()
        return self.val_loader

    def test_dataloader(self):
        self._setup_test()
        self.test_loader_instance = DataLoader(
            dataset=self.data_test,
            batch_size=1,
            shuffle=False,
            **self._loader_kwargs("test"),
        )
        return self.test_loader_instance

    def _clear_dataset_cache(self, dataset: Optional[Dataset]):
        if dataset is None:
            return
        for attr in (
            "_pos_seg_cache",
            "_neg_seg_cache",
            "_mmap_cache",
            "segment_buffer",
            "start_end_buffer",
        ):
            value = getattr(dataset, attr, None)
            if hasattr(value, "clear"):
                value.clear()
        order = getattr(dataset, "_mmap_cache_order", None)
        if hasattr(order, "clear"):
            order.clear()

    def clear_runtime_caches(self, split: Optional[str] = None):
        split_key = self._stage_key(split)
        if split_key in (None, "fit", "validate"):
            self._clear_dataset_cache(self.dataset)
            self._clear_dataset_cache(self.val_dataset)
        if split_key in (None, "test", "predict"):
            self._clear_dataset_cache(self.data_test)
