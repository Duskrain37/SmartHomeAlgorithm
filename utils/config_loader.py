import json
from pathlib import Path
from typing import Any, Dict, List, Optional

class ConfigLoader:
    """配置文件加载器"""

    def __init__(
        self,
        config_dir: str = "config/scenarios",
        dataset_index_path: str = "config/scenario_index.json",
        catalog_path: str = "config/datasets/catalog.json",
        dataset_id: Optional[str] = None,
    ):
        self.catalog_path = Path(catalog_path)
        self.config_dir = Path(config_dir)
        self.dataset_index_path = Path(dataset_index_path)
        self.bundle_path: Optional[Path] = None
        self.active_dataset_id: Optional[str] = None
        self._bundle_cache: Optional[Dict[str, Dict[str, Any]]] = None

        if dataset_id:
            self.set_dataset(dataset_id)

    def _load_catalog(self) -> Dict[str, Any]:
        if not self.catalog_path.exists():
            return {}

        with open(self.catalog_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, dict):
            raise ValueError(f"catalog 文件格式错误: {self.catalog_path}")
        return payload

    def list_datasets(self) -> List[str]:
        payload = self._load_catalog()
        datasets = payload.get("datasets", {})
        if not isinstance(datasets, dict):
            return []
        return sorted([k for k in datasets.keys() if isinstance(k, str)])

    def get_active_dataset_info(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.active_dataset_id,
            "config_dir": str(self.config_dir),
            "dataset_index_path": str(self.dataset_index_path),
            "bundle_path": str(self.bundle_path) if self.bundle_path else None,
            "catalog_path": str(self.catalog_path),
        }

    def set_dataset(self, dataset_id: str) -> None:
        payload = self._load_catalog()
        datasets = payload.get("datasets", {})
        if not isinstance(datasets, dict) or dataset_id not in datasets:
            raise KeyError(f"dataset 不存在: {dataset_id}")

        item = datasets[dataset_id]
        if not isinstance(item, dict):
            raise ValueError(f"dataset 配置格式错误: {dataset_id}")

        scenario_dir = item.get("scenario_dir", "")
        index_path = item.get("index_path", "")
        if not isinstance(scenario_dir, str) or not scenario_dir:
            raise ValueError(f"dataset 缺少 scenario_dir: {dataset_id}")
        if not isinstance(index_path, str) or not index_path:
            raise ValueError(f"dataset 缺少 index_path: {dataset_id}")

        self.config_dir = Path(scenario_dir)
        self.dataset_index_path = Path(index_path)
        bundle_path = item.get("bundle_path")
        self.bundle_path = Path(bundle_path) if isinstance(bundle_path, str) and bundle_path else None
        self.active_dataset_id = dataset_id
        self._bundle_cache = None

    def _load_bundle_cache(self) -> Dict[str, Dict[str, Any]]:
        if self._bundle_cache is not None:
            return self._bundle_cache
        if self.bundle_path is None or not self.bundle_path.exists():
            self._bundle_cache = {}
            return self._bundle_cache

        with open(self.bundle_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        scenarios = payload.get("scenarios", [])
        if not isinstance(scenarios, list):
            raise ValueError(f"bundle 文件格式错误: {self.bundle_path}")

        cache: Dict[str, Dict[str, Any]] = {}
        for item in scenarios:
            if not isinstance(item, dict):
                continue
            key = item.get("scenario_key")
            body = item.get("payload")
            if isinstance(key, str) and isinstance(body, dict):
                cache[key] = body

        self._bundle_cache = cache
        return cache

    def _load_dataset_index(self) -> Dict[str, Any]:
        if not self.dataset_index_path.exists():
            return {}

        with open(self.dataset_index_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, dict):
            raise ValueError(f"数据索引文件格式错误: {self.dataset_index_path}")
        return payload

    def _find_scenario_entry(self, scenario_name: str) -> Optional[Dict[str, Any]]:
        payload = self._load_dataset_index()
        scenarios = payload.get("scenarios", [])
        if not isinstance(scenarios, list):
            return None

        for item in scenarios:
            if not isinstance(item, dict):
                continue
            name = item.get("scenario_name") or item.get("name")
            if isinstance(name, str) and name == scenario_name:
                return item
        return None

    def list_available_splits(self) -> List[str]:
        """列出索引中可用的 split 名称"""
        payload = self._load_dataset_index()
        scenarios = payload.get("scenarios", [])
        if not isinstance(scenarios, list):
            return []

        splits = sorted({item.get("split") for item in scenarios if isinstance(item, dict) and item.get("split")})
        return [str(s) for s in splits]

    def list_scenarios_by_split(self, split: str) -> List[str]:
        """按 split 列出场景名称（来自索引文件）"""
        payload = self._load_dataset_index()
        scenarios = payload.get("scenarios", [])
        if not isinstance(scenarios, list):
            return []

        names: List[str] = []
        for item in scenarios:
            if not isinstance(item, dict):
                continue
            if str(item.get("split", "")).lower() != str(split).lower():
                continue
            scenario_name = item.get("scenario_name") or item.get("name")
            if isinstance(scenario_name, str) and scenario_name:
                names.append(scenario_name)
        return names

    def get_scenario_entries_by_split(self, split: str) -> List[Dict[str, Any]]:
        """按 split 获取完整场景条目（保留 metadata）"""
        payload = self._load_dataset_index()
        scenarios = payload.get("scenarios", [])
        if not isinstance(scenarios, list):
            return []
        return [
            item
            for item in scenarios
            if isinstance(item, dict)
            and str(item.get("split", "")).lower() == str(split).lower()
        ]
        
    def load_scenario(self, scenario_name: str) -> Dict[str, Any]:
        """加载指定场景的配置文件"""
        bundle_cache = self._load_bundle_cache()
        if scenario_name in bundle_cache:
            return bundle_cache[scenario_name]

        config_path = self.config_dir / f"{scenario_name}.json"

        # 优先兼容传统路径
        if not config_path.exists():
            # 尝试从 index 条目的 source 字段定位
            entry = self._find_scenario_entry(scenario_name)
            if isinstance(entry, dict):
                source = entry.get("source")
                if isinstance(source, str) and source:
                    source_path = Path(source)
                    if not source_path.is_absolute():
                        source_path = Path.cwd() / source_path
                    if source_path.exists():
                        config_path = source_path

        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        return config
    
    def list_scenarios(self, split: Optional[str] = None) -> List[str]:
        """列出可用场景；当传入 split 时优先从索引文件读取"""
        if split:
            names = self.list_scenarios_by_split(split)
            return names

        if not self.config_dir.exists():
            return []

        scenario_files = list(self.config_dir.glob("*.json"))
        return [f.stem for f in scenario_files]
    
    def load_all_scenarios(self, split: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """加载场景配置；可按 split 过滤"""
        scenarios = {}
        for scenario_name in self.list_scenarios(split=split):
            try:
                scenarios[scenario_name] = self.load_scenario(scenario_name)
            except Exception as e:
                print(f"加载场景 {scenario_name} 失败: {e}")
        
        return scenarios