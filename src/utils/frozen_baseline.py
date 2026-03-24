from typing import Dict, Tuple


def _collect_mismatches(target_cfg, expected: Dict[str, object], prefix: str) -> Dict[str, Tuple[object, object]]:
    mismatches = {}
    for key, expected_value in expected.items():
        current = getattr(target_cfg, key, None)
        if current != expected_value:
            mismatches[f"{prefix}.{key}"] = (current, expected_value)
    return mismatches


def assert_frozen_base_constraints(config):
    """Validate locked knobs when frozen few-shot mode is enabled."""

    frozen_cfg = getattr(config, "frozen_base", None)
    if frozen_cfg is None or not bool(getattr(frozen_cfg, "enabled", False)):
        return
    frozen_locked = getattr(config, "frozen_locked", None)
    if frozen_locked is None:
        raise ValueError("frozen_base.enabled=true requires a frozen_locked section in the config.")

    mismatches = {}
    train_locked = getattr(frozen_locked, "train", None)
    if train_locked is not None:
        mismatches.update(
            _collect_mismatches(
                config.train_param,
                {key: train_locked[key] for key in train_locked.keys()},
                "train_param",
            )
        )
    eval_locked = getattr(frozen_locked, "eval", None)
    if eval_locked is not None:
        mismatches.update(
            _collect_mismatches(
                config.eval_param,
                {key: eval_locked[key] for key in eval_locked.keys()},
                "eval_param",
            )
        )
    if not mismatches:
        return

    details = "; ".join(
        f"{name}=<{cur}> expected <{exp}>"
        for name, (cur, exp) in sorted(mismatches.items())
    )
    raise ValueError(
        "Frozen few-shot base constraints violated. "
        "Only encoder/fusion/post-processing knobs are expected to vary. "
        f"Mismatch: {details}"
    )
