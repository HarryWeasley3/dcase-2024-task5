import os

# Avoid numba cache issues when librosa is imported during datamodule setup.
os.environ.setdefault("NUMBA_DISABLE_CACHING", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
# Ensure CUDA visibility for GPU testing if not explicitly set by the user.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import dotenv
import hydra
from omegaconf import DictConfig
import torch

# load environment variables from `.env` file if it exists
# recursively searches for `.env` in all folders starting from work dir
dotenv.load_dotenv(override=True)

# Quick CUDA visibility check for debugging GPU test runs
print(
    "CUDA_VISIBLE_DEVICES=%s torch.cuda.is_available=%s torch.cuda.device_count=%s"
    % (
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch.cuda.is_available(),
        torch.cuda.device_count(),
    )
)


@hydra.main(config_path="configs/", config_name="test.yaml")
def main(config: DictConfig):

    # Imports can be nested inside @hydra.main to optimize tab completion
    # https://github.com/facebookresearch/hydra/issues/934
    from src import utils
    from src.testing_pipeline import test

    # Applies optional utilities
    utils.extras(config)

    # Evaluate model
    return test(config)


if __name__ == "__main__":
    main()
