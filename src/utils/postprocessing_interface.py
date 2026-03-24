from typing import Tuple

from src.utils.post_proc import post_processing as legacy_post_processing
from src.utils.post_proc_new import post_processing as fixed_length_post_processing


def _run_none(_val_path: str, raw_evaluation_file: str, _dataset: str, _param: float) -> str:
    return raw_evaluation_file


def _run_post_proc_new(
    val_path: str,
    raw_evaluation_file: str,
    dataset: str,
    param: float,
    alpha: str,
) -> str:
    output_file = f"{alpha}/Eval_{dataset}_canonical_postproc_new_{param:.2f}.csv"
    fixed_length_post_processing(
        val_path,
        raw_evaluation_file,
        output_file,
        threshold_length=param,
    )
    return output_file


def _run_post_proc(
    val_path: str,
    raw_evaluation_file: str,
    dataset: str,
    param: float,
    alpha: str,
) -> str:
    output_file = f"{alpha}/Eval_{dataset}_canonical_postproc_{param:.2f}.csv"
    legacy_post_processing(
        val_path,
        raw_evaluation_file,
        output_file,
        threshold=param,
        min_duration_sec=0.1,
    )
    return output_file


def run_postprocessing(
    mode: str,
    val_path: str,
    raw_evaluation_file: str,
    dataset: str,
    param: float,
    alpha: str,
) -> Tuple[str, str]:
    """Unified post-processing interface for frozen few-shot evaluation."""

    normalized = str(mode).strip().lower()
    if normalized in {"none", "raw"}:
        return _run_none(val_path, raw_evaluation_file, dataset, param), "FrozenEval_raw"
    if normalized == "post_proc_new":
        output = _run_post_proc_new(
            val_path=val_path,
            raw_evaluation_file=raw_evaluation_file,
            dataset=dataset,
            param=param,
            alpha=alpha,
        )
        return output, f"FrozenEval_post_proc_new_{param:.2f}"
    if normalized == "post_proc":
        output = _run_post_proc(
            val_path=val_path,
            raw_evaluation_file=raw_evaluation_file,
            dataset=dataset,
            param=param,
            alpha=alpha,
        )
        return output, f"FrozenEval_post_proc_{param:.2f}"
    raise ValueError(f"Unsupported eval.postproc_mode: {mode}")
