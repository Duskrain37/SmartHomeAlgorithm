from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List


def _canonical_hash(payload: Dict[str, Any]) -> str:
    dumped = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def build_dataset_bundle(
    scenario_dir: Path,
    index_path: Path,
    output_path: Path,
    dataset_id: str,
) -> Dict[str, Any]:
    scenario_dir = scenario_dir.resolve()
    index_path = index_path.resolve()
    output_path = output_path.resolve()

    if not index_path.exists():
        raise FileNotFoundError(f"index 文件不存在: {index_path}")

    with open(index_path, "r", encoding="utf-8") as f:
        index_payload = json.load(f)

    entries = index_payload.get("scenarios", [])
    if not isinstance(entries, list):
        raise ValueError("index 中 scenarios 必须为数组")

    bundle_entries: List[Dict[str, Any]] = []
    split_counts: Dict[str, int] = {}

    for item in entries:
        if not isinstance(item, dict):
            continue

        scenario_key = item.get("scenario_name")
        if not isinstance(scenario_key, str) or not scenario_key:
            continue

        source = item.get("source")
        if isinstance(source, str) and source:
            source_path = Path(source)
        else:
            source_path = scenario_dir / f"{scenario_key}.json"

        if not source_path.exists():
            raise FileNotFoundError(f"场景文件不存在: {source_path}")

        with open(source_path, "r", encoding="utf-8") as f:
            scenario_payload = json.load(f)

        split = str(item.get("split", "unknown"))
        template_id = str(item.get("template_id", scenario_payload.get("template_id", "generic")))

        split_counts[split] = split_counts.get(split, 0) + 1
        bundle_entries.append(
            {
                "sample_id": item.get("sample_id"),
                "scenario_key": scenario_key,
                "split": split,
                "template_id": template_id,
                "payload_hash": _canonical_hash(scenario_payload),
                "payload": scenario_payload,
            }
        )

    bundle_payload: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "bundle_version": 1,
        "schema": "smart_home_scenario_bundle_v1",
        "count": len(bundle_entries),
        "index_seed": index_payload.get("seed"),
        "split_counts": split_counts,
        "scenarios": bundle_entries,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(bundle_payload, f, ensure_ascii=False, indent=2)

    return {
        "output_path": str(output_path),
        "count": len(bundle_entries),
        "split_counts": split_counts,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="将多场景 JSON 打包为单文件 bundle。")
    parser.add_argument("--scenario-dir", type=str, required=True)
    parser.add_argument("--index-path", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--dataset-id", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_dataset_bundle(
        scenario_dir=Path(args.scenario_dir),
        index_path=Path(args.index_path),
        output_path=Path(args.output_path),
        dataset_id=args.dataset_id,
    )
    print(f"bundle 构建完成: {result}")


if __name__ == "__main__":
    main()
