from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.auto_split_scenarios import build_or_update_index
from experiments.assess_dataset_quality import assess_dataset_quality
from experiments.build_dataset_bundle import build_dataset_bundle


DEVICE_LIBRARY: Dict[str, Dict[str, Any]] = {
    "temperature": {"range_min": 18, "range_max": 30, "unit": "°C", "priority": 1.0},
    "light": {"range_min": 0, "range_max": 100, "unit": "%", "priority": 0.9},
    "volume": {"range_min": 0, "range_max": 100, "unit": "%", "priority": 0.8},
    "humidity": {"range_min": 30, "range_max": 75, "unit": "%", "priority": 0.85},
    "air_quality": {"range_min": 0, "range_max": 100, "unit": "%", "priority": 0.7},
}

TEMPLATES: List[Dict[str, Any]] = [
    {
        "template_id": "family_daily",
        "devices": ["temperature", "light", "volume"],
        "roles": ["adult", "adult", "teen", "child"],
        "base_pref": {"temperature": 24, "light": 62, "volume": 30},
    },
    {
        "template_id": "work_study",
        "devices": ["temperature", "light", "volume", "humidity"],
        "roles": ["adult", "adult", "teen"],
        "base_pref": {"temperature": 23, "light": 76, "volume": 15, "humidity": 46},
    },
    {
        "template_id": "social_event",
        "devices": ["temperature", "light", "volume", "humidity"],
        "roles": ["adult", "adult", "adult", "elder"],
        "base_pref": {"temperature": 24, "light": 72, "volume": 58, "humidity": 47},
    },
    {
        "template_id": "weather_energy",
        "devices": ["temperature", "light", "humidity", "air_quality"],
        "roles": ["adult", "adult", "elder"],
        "base_pref": {"temperature": 25, "light": 55, "humidity": 48, "air_quality": 70},
    },
    {
        "template_id": "baby_care",
        "devices": ["temperature", "light", "volume", "humidity"],
        "roles": ["infant", "adult", "adult"],
        "base_pref": {"temperature": 24.5, "light": 18, "volume": 8, "humidity": 53},
    },
    {
        "template_id": "elderly_support",
        "devices": ["temperature", "light", "volume", "humidity"],
        "roles": ["elder", "adult", "adult"],
        "base_pref": {"temperature": 25, "light": 52, "volume": 20, "humidity": 50},
    },
    {
        "template_id": "fitness",
        "devices": ["temperature", "light", "volume", "air_quality"],
        "roles": ["adult", "adult", "teen"],
        "base_pref": {"temperature": 22, "light": 80, "volume": 62, "air_quality": 78},
    },
    {
        "template_id": "away_mode",
        "devices": ["temperature", "light", "humidity", "air_quality"],
        "roles": ["adult", "adult"],
        "base_pref": {"temperature": 26, "light": 20, "humidity": 45, "air_quality": 68},
    },
]


def _clip_pref(device: str, value: float) -> float:
    spec = DEVICE_LIBRARY[device]
    return float(np.clip(value, spec["range_min"], spec["range_max"]))


def _build_devices(device_names: List[str]) -> List[Dict[str, Any]]:
    return [{"name": d, **DEVICE_LIBRARY[d]} for d in device_names]


def _build_users(
    rng: np.random.Generator,
    template: Dict[str, Any],
    scenario_idx: int,
) -> List[Dict[str, Any]]:
    users: List[Dict[str, Any]] = []
    roles = list(template["roles"])

    extra_count = int(rng.integers(0, 3))
    role_pool = ["adult", "teen", "elder", "child", "pet"]
    for _ in range(extra_count):
        roles.append(str(rng.choice(role_pool)))

    for i, role in enumerate(roles):
        user_id = f"u_{scenario_idx:04d}_{i+1}"
        preferences: Dict[str, float] = {}

        for d in template["devices"]:
            base = float(template["base_pref"][d])
            noise = float(rng.normal(0, 2.8 if d == "temperature" else 10.0))
            preferences[d] = _clip_pref(d, base + noise)

        sensitivity = float(np.clip(rng.normal(2.1, 0.7), 0.6, 3.5))
        weight = float(np.clip(rng.normal(1.0, 0.25), 0.6, 1.6))
        active = bool(rng.random() > 0.08)

        users.append(
            {
                "id": user_id,
                "role": role,
                "preferences": preferences,
                "sensitivity": sensitivity,
                "weight": weight,
                "active": active,
            }
        )

    if not any(u["active"] for u in users):
        users[0]["active"] = True

    return users


def _build_scenario_payload(
    rng: np.random.Generator,
    template: Dict[str, Any],
    scenario_idx: int,
) -> Tuple[str, Dict[str, Any]]:
    template_id = str(template["template_id"])
    scenario_name = f"synthetic_{template_id}_{scenario_idx:04d}"

    payload: Dict[str, Any] = {
        "scenario_id": f"GS{scenario_idx:04d}",
        "scenario_name": f"Synthetic {template_id} {scenario_idx:04d}",
        "description": f"Auto-generated scenario #{scenario_idx} based on template {template_id}.",
        "template_id": template_id,
        "metadata": {
            "template_id": template_id,
            "source": "synthetic_generator_v1",
            "generation_seed": int(rng.integers(1, 10_000_000)),
        },
        "devices": _build_devices(template["devices"]),
        "users": _build_users(rng, template, scenario_idx),
    }
    return scenario_name, payload


def generate_synthetic_dataset(
    dataset_id: str,
    output_dir: Path,
    index_path: Path,
    bundle_path: Path,
    quality_report_json_path: Path,
    quality_report_md_path: Path,
    count: int,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    overwrite: bool,
) -> None:
    if count <= 0:
        raise ValueError("count 必须大于 0")

    output_dir = output_dir.resolve()
    index_path = index_path.resolve()

    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if overwrite and index_path.exists():
        index_path.unlink()

    rng = np.random.default_rng(seed)

    for i in range(1, count + 1):
        template = TEMPLATES[(i - 1) % len(TEMPLATES)]
        # Keep deterministic diversity with seeded random template jitter.
        if rng.random() < 0.25:
            template = TEMPLATES[int(rng.integers(0, len(TEMPLATES)))]

        scenario_name, payload = _build_scenario_payload(rng, template, i)
        file_path = output_dir / f"{scenario_name}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    build_or_update_index(
        scenarios_dir=output_dir,
        index_path=index_path,
        seed=seed,
        ratios={"train": train_ratio, "val": val_ratio, "test": test_ratio},
        dry_run=False,
    )

    build_dataset_bundle(
        scenario_dir=output_dir,
        index_path=index_path,
        output_path=bundle_path,
        dataset_id=dataset_id,
    )

    report = assess_dataset_quality(
        bundle_path=bundle_path,
        report_json_path=quality_report_json_path,
        report_md_path=quality_report_md_path,
        target_ratios={"train": train_ratio, "val": val_ratio, "test": test_ratio},
        seed=seed,
    )
    print(
        "质量评估: "
        f"score={report['reliability_score']:.2f}, verdict={report['verdict']}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成合成智能家居场景数据集并自动 split。")
    parser.add_argument("--output-dir", type=str, default="config/datasets/generated_100/scenarios")
    parser.add_argument("--index-path", type=str, default="config/datasets/generated_100/scenario_index.json")
    parser.add_argument("--bundle-path", type=str, default="config/datasets/generated_100/dataset_bundle.json")
    parser.add_argument("--quality-report-json", type=str, default="config/datasets/generated_100/quality_report.json")
    parser.add_argument("--quality-report-md", type=str, default="config/datasets/generated_100/quality_report.md")
    parser.add_argument("--dataset-id", type=str, default="generated_100")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    generate_synthetic_dataset(
        dataset_id=args.dataset_id,
        output_dir=(root / args.output_dir),
        index_path=(root / args.index_path),
        bundle_path=(root / args.bundle_path),
        quality_report_json_path=(root / args.quality_report_json),
        quality_report_md_path=(root / args.quality_report_md),
        count=args.count,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        overwrite=bool(args.overwrite),
    )


if __name__ == "__main__":
    main()
