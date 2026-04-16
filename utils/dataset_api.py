from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple

from core.scenario import DynamicScenario
from utils.config_loader import ConfigLoader


class ScenarioDataset:
    """基于 ConfigLoader 的统一数据集访问层。"""

    def __init__(self, loader: ConfigLoader):
        self.loader = loader

    def list_splits(self) -> List[str]:
        return self.loader.list_available_splits()

    def list_scenario_names(self, split: Optional[str] = None) -> List[str]:
        return self.loader.list_scenarios(split=split)

    def iter_configs(
        self,
        split: Optional[str] = None,
        scenario_names: Optional[List[str]] = None,
    ) -> Iterator[Tuple[str, Dict[str, object]]]:
        names = scenario_names if scenario_names is not None else self.list_scenario_names(split=split)
        for name in names:
            yield name, self.loader.load_scenario(name)

    def iter_dynamic_scenarios(
        self,
        split: Optional[str] = None,
        scenario_names: Optional[List[str]] = None,
    ) -> Iterator[Tuple[str, DynamicScenario]]:
        for name, config in self.iter_configs(split=split, scenario_names=scenario_names):
            yield name, DynamicScenario.from_config(config)

    def split_stats(self) -> Dict[str, int]:
        stats: Dict[str, int] = {}
        for split in self.list_splits():
            stats[split] = len(self.list_scenario_names(split=split))
        return stats
