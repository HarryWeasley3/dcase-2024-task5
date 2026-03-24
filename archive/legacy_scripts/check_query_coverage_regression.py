import argparse
import json
import os

from debug_evidence_eval import build_dataset, load_config


def largest_hole_sec(selection_info):
    holes = selection_info.get("hole_intervals_sec", []) or selection_info.get("hole_intervals_sec_preview", [])
    if not holes:
        return 0.0
    return max(float(end) - float(start) for start, end in holes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--query-window-cap", type=int, default=5000)
    parser.add_argument("--subset", default="PB")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset = build_dataset(cfg)

    rows = []
    failures = []
    for csv_path in dataset.all_csv_files:
        subset = os.path.basename(os.path.dirname(csv_path))
        if subset != args.subset:
            continue
        head = dataset.inspect_query_selection(csv_path, mode="head_tail_cap", cap=args.query_window_cap)
        uniform = dataset.inspect_query_selection(csv_path, mode="uniform_cap", cap=args.query_window_cap)
        allw = dataset.inspect_query_selection(csv_path, mode="all_windows_streaming", cap=args.query_window_cap)

        head_hole = largest_hole_sec(head)
        uniform_hole = largest_hole_sec(uniform)
        all_hole = largest_hole_sec(allw)

        row = {
            "audio_name": head["audio_name"],
            "subset": subset,
            "head_tail": {
                "selection_ratio": head["selection_ratio"],
                "gt_coverage_ratio": head["gt_events_covered"] / head["gt_event_count_post5"] if head["gt_event_count_post5"] > 0 else 0.0,
                "largest_hole_sec": head_hole,
            },
            "uniform_cap": {
                "selection_ratio": uniform["selection_ratio"],
                "gt_coverage_ratio": uniform["gt_events_covered"] / uniform["gt_event_count_post5"] if uniform["gt_event_count_post5"] > 0 else 0.0,
                "largest_hole_sec": uniform_hole,
            },
            "all_windows_streaming": {
                "selection_ratio": allw["selection_ratio"],
                "gt_coverage_ratio": allw["gt_events_covered"] / allw["gt_event_count_post5"] if allw["gt_event_count_post5"] > 0 else 0.0,
                "largest_hole_sec": all_hole,
            },
        }
        rows.append(row)

        if allw["hole_interval_count"] != 0:
            failures.append(f"{head['audio_name']}: all_windows_streaming still has holes")
        if uniform_hole > head_hole + 1e-6:
            failures.append(f"{head['audio_name']}: uniform_cap has a larger hole than head_tail_cap")

    out = {"rows": rows, "failures": failures}
    print(json.dumps(out, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
