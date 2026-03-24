import argparse
import json

import torch

from compare_timeline_patch import build_index_lookup, run_regression_check
from debug_evidence_eval import DEFAULT_FILES, build_dataset, build_model, load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--files", nargs="*", default=DEFAULT_FILES[:4])
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset(cfg)
    model = build_model(cfg, device)
    lookup = build_index_lookup(dataset)
    files = [f for f in args.files if f in lookup]

    result = run_regression_check(model, dataset, files)
    print(json.dumps(result, indent=2))

    failures = [
        row for row in result["checks"]
        if row["timeline_mode"] == "global_grid"
        and (
            (not row["monotonic_preview"])
            or (not row["onset_le_offset"])
            or (not row["events_in_reasonable_range"])
        )
    ]
    if failures:
        raise SystemExit("Timeline regression check failed")


if __name__ == "__main__":
    main()
