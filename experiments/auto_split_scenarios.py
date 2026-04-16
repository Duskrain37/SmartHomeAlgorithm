from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from json import JSONDecodeError
from pathlib import Path
from typing import Dict, List, Tuple

SPLITS: Tuple[str, str, str] = ("train", "val", "test")
DEFAULT_RATIOS: Dict[str, float] = {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15,
}


def _normalized_ratios(ratios: Dict[str, float]) -> Dict[str, float]:
    total = sum(ratios.values())
    if total <= 0:
        raise ValueError("split 比例之和必须大于 0")
    return {k: ratios[k] / total for k in SPLITS}


def _proportional_counts(total: int, ratios: Dict[str, float]) -> Dict[str, int]:
    if total <= 0:
        return {k: 0 for k in SPLITS}

    normalized = _normalized_ratios(ratios)
    raw = {k: total * normalized[k] for k in SPLITS}
    base = {k: int(raw[k]) for k in SPLITS}
    remaining = total - sum(base.values())

    remainders = sorted(
        SPLITS,
        key=lambda k: (raw[k] - base[k], normalized[k]),
        reverse=True,
    )
    for i in range(remaining):
        base[remainders[i % len(remainders)]] += 1
    return base


def _next_sample_index(entries: List[Dict[str, str]]) -> int:
    max_idx = 0
    for item in entries:
        sample_id = str(item.get("sample_id", ""))
        match = re.match(r"scene-(\d+)$", sample_id)
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    return max_idx + 1


def _infer_template_id(scenario_name: str, scenario_payload: Dict[str, object]) -> str:
    if isinstance(scenario_payload.get("template_id"), str) and scenario_payload.get("template_id"):
        return str(scenario_payload["template_id"])

    meta = scenario_payload.get("metadata")
    if isinstance(meta, dict) and isinstance(meta.get("template_id"), str) and meta.get("template_id"):
        return str(meta["template_id"])

    name = scenario_name.lower()
    keyword_map = {
        "work_study": ["office", "study", "work"],
        "social_event": ["party", "guest", "festival"],
        "weather_variant": ["rain", "heatwave", "weather"],
        "family_daily": ["family", "morning", "night", "living"],
        "baby_care": ["baby"],
        "elderly_support": ["elderly"],
        "fitness": ["gym", "workout"],
        "away_mode": ["vacation", "away"],
    }
    for template_id, keywords in keyword_map.items():
        if any(word in name for word in keywords):
            return template_id

    return "generic"


def _deterministic_order(items: List[Dict[str, str]], seed: int) -> List[Dict[str, str]]:
    # Seed-aware stable hash for reproducible assignment without relying on runtime hash randomization.
    def sort_key(item: Dict[str, str]) -> str:
        key = f"{seed}:{item['scenario_name']}:{item['template_id']}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    return sorted(items, key=sort_key)


def _choose_split_by_deficit(current_counts: Dict[str, int], target_counts: Dict[str, int]) -> str:
    deficits = {k: target_counts[k] - current_counts[k] for k in SPLITS}
    positive = [k for k in SPLITS if deficits[k] > 0]
    if positive:
        # Higher deficit first; ties follow SPLITS order.
        return sorted(positive, key=lambda k: (-deficits[k], SPLITS.index(k)))[0]
    return sorted(SPLITS, key=lambda k: (current_counts[k], SPLITS.index(k)))[0]


def build_or_update_index(
    scenarios_dir: Path,
    index_path: Path,
    seed: int,
    ratios: Dict[str, float],
    dry_run: bool,
) -> None:
    scenario_files = sorted(scenarios_dir.glob("*.json"))
    if not scenario_files:
        raise FileNotFoundError(f"未找到场景文件: {scenarios_dir}")

    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise ValueError(f"索引格式错误: {index_path}")
    else:
        payload = {
            "version": 1,
            "description": "Scenario index for dataset split management.",
            "seed": seed,
            "scenarios": [],
        }

    entries = payload.get("scenarios", [])
    if not isinstance(entries, list):
        raise ValueError("索引中的 scenarios 字段必须是列表")

    existing_by_name: Dict[str, Dict[str, str]] = {}
    for item in entries:
        if isinstance(item, dict) and isinstance(item.get("scenario_name"), str):
            existing_by_name[item["scenario_name"]] = item

    new_candidates: List[Dict[str, str]] = []
    invalid_files: List[str] = []
    for fpath in scenario_files:
        scenario_name = fpath.stem
        if scenario_name in existing_by_name:
            continue
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                scenario_payload = json.load(f)
        except JSONDecodeError as exc:
            invalid_files.append(f"{fpath.name}: {exc}")
            continue

        template_id = _infer_template_id(scenario_name, scenario_payload)
        new_candidates.append(
            {
                "scenario_name": scenario_name,
                "template_id": template_id,
                "source": str(fpath.as_posix()),
            }
        )

    if invalid_files:
        print("警告: 以下场景文件 JSON 无效，已跳过:")
        for msg in invalid_files:
            print(f"  - {msg}")

    if not new_candidates:
        print("没有发现新增场景，索引无需更新。")
        return

    new_candidates = _deterministic_order(new_candidates, seed)

    existing_template_split_counts: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {k: 0 for k in SPLITS}
    )
    existing_global_split_counts = {k: 0 for k in SPLITS}

    for item in entries:
        if not isinstance(item, dict):
            continue
        split = str(item.get("split", "")).lower()
        template_id = str(item.get("template_id", "generic"))
        if split not in SPLITS:
            continue
        existing_template_split_counts[template_id][split] += 1
        existing_global_split_counts[split] += 1

    grouped_new: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for item in new_candidates:
        grouped_new[item["template_id"]].append(item)

    assigned_new: List[Dict[str, str]] = []
    overflow_pool: List[Dict[str, str]] = []

    for template_id in sorted(grouped_new.keys()):
        group = grouped_new[template_id]
        existing_counts = existing_template_split_counts[template_id]
        total_template = sum(existing_counts.values()) + len(group)
        desired_counts = _proportional_counts(total_template, ratios)

        remaining_needs = {
            split: max(0, desired_counts[split] - existing_counts.get(split, 0))
            for split in SPLITS
        }

        ordered = _deterministic_order(group, seed + len(template_id))
        idx = 0
        for split in SPLITS:
            take = min(remaining_needs[split], len(ordered) - idx)
            for _ in range(take):
                rec = ordered[idx]
                idx += 1
                rec["split"] = split
                assigned_new.append(rec)

        while idx < len(ordered):
            overflow_pool.append(ordered[idx])
            idx += 1

    current_global_counts = existing_global_split_counts.copy()
    for item in assigned_new:
        current_global_counts[item["split"]] += 1

    total_all = len(entries) + len(new_candidates)
    desired_global_counts = _proportional_counts(total_all, ratios)

    overflow_pool = _deterministic_order(overflow_pool, seed + 999)
    for item in overflow_pool:
        split = _choose_split_by_deficit(current_global_counts, desired_global_counts)
        item["split"] = split
        current_global_counts[split] += 1
        assigned_new.append(item)

    start_idx = _next_sample_index(entries)
    assigned_new = _deterministic_order(assigned_new, seed + 2048)

    for i, item in enumerate(assigned_new):
        entries.append(
            {
                "sample_id": f"scene-{start_idx + i:04d}",
                "scenario_name": item["scenario_name"],
                "split": item["split"],
                "template_id": item["template_id"],
                "source": item["source"],
            }
        )

    payload["seed"] = seed
    payload["scenarios"] = sorted(
        entries,
        key=lambda x: str(x.get("sample_id", "")),
    )

    added_split_counts = {k: 0 for k in SPLITS}
    for item in assigned_new:
        added_split_counts[item["split"]] += 1

    print(f"新增场景: {len(new_candidates)}")
    print(
        "新增 split 分布: "
        + ", ".join([f"{k}={added_split_counts[k]}" for k in SPLITS])
    )
    print(
        "更新后全量 split 分布: "
        + ", ".join([f"{k}={current_global_counts[k]}" for k in SPLITS])
    )

    if dry_run:
        print("dry-run 模式：未写入索引文件。")
        return

    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"索引已更新: {index_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="自动把新增场景按 template_id 分层切分到 train/val/test。"
    )
    parser.add_argument(
        "--scenarios-dir",
        type=str,
        default="config/scenarios",
        help="场景 JSON 目录",
    )
    parser.add_argument(
        "--index-path",
        type=str,
        default="config/scenario_index.json",
        help="场景索引文件路径",
    )
    parser.add_argument("--seed", type=int, default=2026, help="切分随机种子")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="训练集比例")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="测试集比例")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅预览分配结果，不写入文件",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ratios = {
        "train": args.train_ratio,
        "val": args.val_ratio,
        "test": args.test_ratio,
    }
    root = Path(__file__).resolve().parents[1]
    scenarios_dir = (root / args.scenarios_dir).resolve()
    index_path = (root / args.index_path).resolve()

    build_or_update_index(
        scenarios_dir=scenarios_dir,
        index_path=index_path,
        seed=args.seed,
        ratios=ratios,
        dry_run=bool(args.dry_run),
    )


if __name__ == "__main__":
    main()
