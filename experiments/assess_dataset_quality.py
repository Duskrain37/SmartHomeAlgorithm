from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-12
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    return float(0.5 * (kl_pm + kl_qm))


def _canonical_hash(payload: Dict[str, Any]) -> str:
    dumped = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def _bootstrap_ci(values: np.ndarray, seed: int, n_bootstrap: int = 2000) -> Tuple[float, float]:
    if values.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(n_bootstrap, dtype=float)
    n = values.size
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        means[i] = float(np.mean(values[idx]))
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def assess_dataset_quality(
    bundle_path: Path,
    report_json_path: Path,
    report_md_path: Path,
    target_ratios: Dict[str, float],
    seed: int,
) -> Dict[str, Any]:
    with open(bundle_path, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    scenarios = bundle.get("scenarios", [])
    if not isinstance(scenarios, list):
        raise ValueError("bundle.scenarios 必须是数组")

    required_top_keys = {"scenario_id", "scenario_name", "devices", "users"}
    required_device_keys = {"name", "range_min", "range_max", "unit", "priority"}
    required_user_keys = {"id", "preferences", "sensitivity", "weight"}

    invalid_records = 0
    pref_range_violations = 0
    no_active_user_records = 0
    active_user_counts: List[int] = []

    split_counts: Dict[str, int] = {}
    template_counts_global: Dict[str, int] = {}
    template_counts_by_split: Dict[str, Dict[str, int]] = {}

    hashes: List[str] = []

    for rec in scenarios:
        if not isinstance(rec, dict):
            invalid_records += 1
            continue

        payload = rec.get("payload")
        if not isinstance(payload, dict):
            invalid_records += 1
            continue

        if not required_top_keys.issubset(payload.keys()):
            invalid_records += 1
            continue

        devices = payload.get("devices", [])
        users = payload.get("users", [])
        if not isinstance(devices, list) or not isinstance(users, list) or not devices or not users:
            invalid_records += 1
            continue

        device_ranges: Dict[str, Tuple[float, float]] = {}
        valid_device_block = True
        for d in devices:
            if not isinstance(d, dict) or not required_device_keys.issubset(d.keys()):
                valid_device_block = False
                break
            name = str(d["name"])
            rmin = float(d["range_min"])
            rmax = float(d["range_max"])
            if rmin >= rmax:
                valid_device_block = False
                break
            device_ranges[name] = (rmin, rmax)

        if not valid_device_block:
            invalid_records += 1
            continue

        active_count = 0
        for u in users:
            if not isinstance(u, dict) or not required_user_keys.issubset(u.keys()):
                invalid_records += 1
                continue
            if bool(u.get("active", True)):
                active_count += 1
            prefs = u.get("preferences", {})
            if not isinstance(prefs, dict):
                invalid_records += 1
                continue
            for dev_name, value in prefs.items():
                if dev_name not in device_ranges:
                    pref_range_violations += 1
                    continue
                rmin, rmax = device_ranges[dev_name]
                v = float(value)
                if v < rmin or v > rmax:
                    pref_range_violations += 1

        if active_count == 0:
            no_active_user_records += 1
        active_user_counts.append(active_count)

        split = str(rec.get("split", "unknown"))
        split_counts[split] = split_counts.get(split, 0) + 1

        template_id = str(rec.get("template_id", payload.get("template_id", "generic")))
        template_counts_global[template_id] = template_counts_global.get(template_id, 0) + 1
        split_templates = template_counts_by_split.setdefault(split, {})
        split_templates[template_id] = split_templates.get(template_id, 0) + 1

        hashes.append(_canonical_hash(payload))

    total = len(scenarios)
    unique_hashes = len(set(hashes))
    duplicate_count = total - unique_hashes

    observed_ratios: Dict[str, float] = {}
    ratio_abs_errors: Dict[str, float] = {}
    for split in ["train", "val", "test"]:
        observed = float(split_counts.get(split, 0) / total) if total else 0.0
        target = float(target_ratios.get(split, 0.0))
        observed_ratios[split] = observed
        ratio_abs_errors[split] = abs(observed - target)

    templates = sorted(template_counts_global.keys())
    if templates:
        global_vec = np.array([template_counts_global[t] for t in templates], dtype=float)
    else:
        global_vec = np.array([], dtype=float)

    js_divergence_by_split: Dict[str, float] = {}
    for split in ["train", "val", "test"]:
        split_map = template_counts_by_split.get(split, {})
        split_vec = np.array([split_map.get(t, 0) for t in templates], dtype=float)
        if split_vec.sum() == 0 or global_vec.sum() == 0:
            js_divergence_by_split[split] = 0.0
        else:
            js_divergence_by_split[split] = _js_divergence(split_vec, global_vec)

    auc = np.array(active_user_counts, dtype=float)
    ci_low, ci_high = _bootstrap_ci(auc, seed=seed)

    # Reliability scoring rule (transparent and reproducible)
    score = 100.0
    score -= min(40.0, 40.0 * (invalid_records / max(total, 1)))
    score -= min(20.0, 20.0 * (duplicate_count / max(total, 1)))
    score -= min(15.0, 300.0 * max(ratio_abs_errors.values() or [0.0]))
    score -= min(15.0, 150.0 * max(js_divergence_by_split.values() or [0.0]))
    score -= min(10.0, 10.0 * (no_active_user_records / max(total, 1)))
    score = float(max(0.0, min(100.0, score)))

    verdict = "PASS" if score >= 85.0 and invalid_records == 0 and duplicate_count == 0 else "REVIEW"

    report: Dict[str, Any] = {
        "dataset_id": bundle.get("dataset_id"),
        "count": total,
        "methods": {
            "constraint_validation": "Schema and value-range checks on all records",
            "stratification_similarity": "Jensen-Shannon divergence between split/template distribution and global distribution",
            "duplicate_detection": "SHA-256 canonical payload hash uniqueness",
            "bootstrap_stability": "95% bootstrap CI for mean active users per scenario",
        },
        "integrity": {
            "invalid_records": invalid_records,
            "preference_range_violations": pref_range_violations,
            "records_without_active_users": no_active_user_records,
            "duplicate_count": duplicate_count,
        },
        "split_quality": {
            "split_counts": split_counts,
            "target_ratios": target_ratios,
            "observed_ratios": observed_ratios,
            "ratio_abs_errors": ratio_abs_errors,
            "js_divergence_by_split": js_divergence_by_split,
        },
        "stability": {
            "active_user_mean": float(np.mean(auc)) if auc.size else 0.0,
            "active_user_ci95": [ci_low, ci_high],
        },
        "reliability_score": score,
        "verdict": verdict,
    }

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md_lines = [
        "# Synthetic Dataset Quality Report",
        "",
        f"- dataset_id: {report['dataset_id']}",
        f"- sample_count: {report['count']}",
        f"- reliability_score: {report['reliability_score']:.2f}",
        f"- verdict: {report['verdict']}",
        "",
        "## Scientific Methods",
        "- Constraint Validation: full schema and bound checks",
        "- Stratification Similarity: Jensen-Shannon divergence",
        "- Duplicate Detection: SHA-256 canonical hash",
        "- Bootstrap Stability: 95% CI of active-user mean",
        "",
        "## Integrity",
        f"- invalid_records: {invalid_records}",
        f"- preference_range_violations: {pref_range_violations}",
        f"- records_without_active_users: {no_active_user_records}",
        f"- duplicate_count: {duplicate_count}",
        "",
        "## Split Quality",
        f"- split_counts: {split_counts}",
        f"- observed_ratios: {observed_ratios}",
        f"- ratio_abs_errors: {ratio_abs_errors}",
        f"- js_divergence_by_split: {js_divergence_by_split}",
        "",
        "## Stability",
        f"- active_user_mean: {report['stability']['active_user_mean']:.4f}",
        f"- active_user_ci95: {report['stability']['active_user_ci95']}",
    ]

    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估单文件数据集质量并输出报告。")
    parser.add_argument("--bundle-path", type=str, required=True)
    parser.add_argument("--report-json", type=str, required=True)
    parser.add_argument("--report-md", type=str, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = assess_dataset_quality(
        bundle_path=Path(args.bundle_path),
        report_json_path=Path(args.report_json),
        report_md_path=Path(args.report_md),
        target_ratios={"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio},
        seed=args.seed,
    )
    print(f"质量报告完成: score={report['reliability_score']:.2f}, verdict={report['verdict']}")


if __name__ == "__main__":
    main()
