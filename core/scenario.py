from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from core.device import Device
from core.user import User

class DynamicScenario:
    """动态场景管理类"""
    
    def __init__(
        self,
        scenario_name: str,
        devices: List[Device],
        users: List[User],
        description: str = "",
        ambient_state: Optional[Dict[str, float]] = None,
        perception_settings: Optional[Dict[str, Any]] = None,
    ):
        self.scenario_name = scenario_name
        self.description = description
        self.devices = {device.name: device for device in devices}
        self.users = {user.user_id: user for user in users}
        self.active_users = [user.user_id for user in users if user.active]
        self.ambient_state = {
            "light": 40.0,
            "temperature": 24.0,
            "humidity": 50.0,
            "sound": 20.0,
        }
        if isinstance(ambient_state, dict):
            for key, value in ambient_state.items():
                self.ambient_state[str(key).lower()] = float(value)

        self.perception_settings = self._build_perception_settings(perception_settings)
        
        # 设备顺序列表（用于向量化操作）
        self.device_list = list(self.devices.keys())
        self.metric_to_devices = self._group_devices_by_metric()
        
        # 预计算用户权重（用于加权满意度）
        self.user_weights = {user_id: self.users[user_id].weight 
                            for user_id in self.active_users}

    def _build_perception_settings(self, settings: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        defaults = {
            # 距离衰减参数：sigma 越大影响范围越广，p 越大近距离优势越明显
            "light": {"sigma": 2.5, "p": 2.0, "distance_sensitive": True},
            "sound": {"sigma": 2.0, "p": 2.0, "distance_sensitive": True},
            # 温湿度是“环境基线 + 设备局部影响”的融合
            "temperature": {
                "sigma": 3.0,
                "p": 1.5,
                "distance_sensitive": False,
                "eta_min": 0.15,
                "eta_max": 0.75,
                "lambda": 3.5,
            },
            "humidity": {
                "sigma": 3.0,
                "p": 1.5,
                "distance_sensitive": False,
                "eta_min": 0.10,
                "eta_max": 0.60,
                "lambda": 4.0,
            },
            "epsilon": 1e-8,
        }
        if isinstance(settings, dict):
            for metric, conf in settings.items():
                if isinstance(conf, dict) and isinstance(defaults.get(metric), dict):
                    defaults[metric].update(conf)
        return defaults

    def _group_devices_by_metric(self) -> Dict[str, List[str]]:
        grouped: Dict[str, List[str]] = {}
        for name in self.device_list:
            metric = self.get_device_metric(name)
            grouped.setdefault(metric, []).append(name)
        return grouped

    def get_device_metric(self, device_name: str) -> str:
        device = self.devices[device_name]
        metric = str(device.device_type).lower()
        # 统一口径：volume/speaker 都映射到 sound
        if metric in ("volume", "speaker"):
            return "sound"
        if metric.startswith("light"):
            return "light"
        return metric

    def _metric_range(self, metric: str) -> Tuple[float, float]:
        names = self.metric_to_devices.get(metric, [])
        if names:
            mins = [self.devices[n].range_min for n in names]
            maxs = [self.devices[n].range_max for n in names]
            return float(min(mins)), float(max(maxs))
        if metric == "temperature":
            return 16.0, 34.0
        if metric == "humidity":
            return 20.0, 80.0
        if metric in ("light", "sound"):
            return 0.0, 100.0
        return 0.0, 1.0

    def get_preference_for_device(self, user_id: str, device_name: str) -> Optional[float]:
        user = self.users[user_id]
        metric = self.get_device_metric(device_name)
        pref = user.get_preference(device_name)
        if pref is not None:
            return pref
        return user.get_preference(metric)

    @staticmethod
    def _distance(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
        # 三维欧氏距离: r = sqrt((x_u-x_d)^2 + (y_u-y_d)^2 + (z_u-z_d)^2)
        return float(np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))

    def _distance_weight(self, metric: str, distance: float, effect_strength: float) -> float:
        conf = self.perception_settings.get(metric, {})
        sigma = float(conf.get("sigma", 2.5))
        p = float(conf.get("p", 2.0))
        epsilon = float(self.perception_settings.get("epsilon", 1e-8))
        sigma = max(sigma, epsilon)
        # 距离衰减权重: w_tilde = q * exp(-(r/sigma)^p)
        # q(effect_strength) 表示设备性能差异，sigma/p 控制衰减范围与陡峭程度
        return float(effect_strength * np.exp(-((distance / sigma) ** p)))

    def _device_effect_value(self, device: Device, raw_value: float) -> float:
        # 支持设备性能差异：通过 effect_strength 放大/缩小设备作用
        clipped = device.clip_value(raw_value)
        return float(clipped * max(0.1, device.effect_strength))

    def _local_metric_value(
        self,
        user: User,
        metric: str,
        device_values: Dict[str, float],
    ) -> float:
        names = self.metric_to_devices.get(metric, [])
        if not names:
            return float(self.ambient_state.get(metric, 0.0))

        numerator = 0.0
        denominator = 0.0
        for name in names:
            device = self.devices[name]
            dist = self._distance(user.position, device.position)
            weight = self._distance_weight(metric, dist, device.effect_strength)
            numerator += weight * self._device_effect_value(device, device_values[name])
            denominator += weight

        epsilon = float(self.perception_settings.get("epsilon", 1e-8))
        # 同类型多设备的局部感知值（加权均值）:
        # s_local(u,k) = sum_d w_tilde(u,d,k)*value_d / sum_d w_tilde(u,d,k)
        return float(numerator / (denominator + epsilon))

    def _blend_with_ambient(self, user: User, metric: str, local_value: float) -> float:
        ambient = float(self.ambient_state.get(metric, local_value))
        conf = self.perception_settings.get(metric, {})
        # 光照和声音强距离相关，直接采用局部加权值
        if bool(conf.get("distance_sensitive", True)):
            return float(local_value)

        names = self.metric_to_devices.get(metric, [])
        if not names:
            return ambient

        nearest = min(self._distance(user.position, self.devices[n].position) for n in names)
        eta_min = float(conf.get("eta_min", 0.15))
        eta_max = float(conf.get("eta_max", 0.75))
        lam = max(float(conf.get("lambda", 3.5)), 1e-8)

        # 中文注释：离设备越近 eta 越大，更受设备影响；远处则更接近环境基线
        # eta = eta_min + (eta_max-eta_min) * exp(-r_nearest/lambda)
        # s = (1-eta)*ambient + eta*s_local
        eta = eta_min + (eta_max - eta_min) * np.exp(-(nearest / lam))
        return float((1.0 - eta) * ambient + eta * local_value)

    def compute_user_perceived_metrics(
        self, user_id: str, device_values: Dict[str, float]
    ) -> Dict[str, float]:
        user = self.users[user_id]
        metrics: Dict[str, float] = {}
        for metric in self.metric_to_devices.keys():
            local_value = self._local_metric_value(user, metric, device_values)
            metrics[metric] = self._blend_with_ambient(user, metric, local_value)
        return metrics

    def solution_to_device_values(self, solution: np.ndarray) -> Dict[str, float]:
        values: Dict[str, float] = {}
        for i, device_name in enumerate(self.device_list):
            values[device_name] = float(solution[i])
        return values
    
    def get_active_users(self) -> List[str]:
        """获取当前活跃用户列表"""
        return self.active_users.copy()
    
    def get_devices(self) -> List[str]:
        """获取设备列表"""
        return self.device_list.copy()
    
    def get_device(self, device_name: str) -> Device:
        """获取设备对象"""
        return self.devices.get(device_name)
    
    def get_user(self, user_id: str) -> User:
        """获取用户对象"""
        return self.users.get(user_id)
    
    def add_user(self, user: User):
        """添加用户"""
        self.users[user.user_id] = user
        if user.active and user.user_id not in self.active_users:
            self.active_users.append(user.user_id)
            self.user_weights[user.user_id] = user.weight
    
    def remove_user(self, user_id: str):
        """移除用户"""
        if user_id in self.users:
            del self.users[user_id]
            if user_id in self.active_users:
                self.active_users.remove(user_id)
                del self.user_weights[user_id]
    
    def set_user_active(self, user_id: str, active: bool):
        """设置用户活跃状态"""
        if user_id in self.users:
            self.users[user_id].set_active(active)
            if active and user_id not in self.active_users:
                self.active_users.append(user_id)
                self.user_weights[user_id] = self.users[user_id].weight
            elif not active and user_id in self.active_users:
                self.active_users.remove(user_id)
                del self.user_weights[user_id]
    
    def get_device_ranges(self) -> List[tuple]:
        """获取所有设备的范围"""
        return [self.devices[device].range for device in self.device_list]
    
    def get_device_bounds(self) -> np.ndarray:
        """获取设备边界（用于优化算法）"""
        bounds = []
        for device in self.device_list:
            d = self.devices[device]
            bounds.append((d.range_min, d.range_max))
        return np.array(bounds)
    
    def evaluate_solution(self, solution: np.ndarray) -> Dict[str, float]:
        """评估解决方案，返回每个用户的满意度"""
        if len(solution) != len(self.device_list):
            raise ValueError(f"解决方案维度不匹配: 期望{len(self.device_list)}维，实际{len(solution)}维")
        
        device_values = self.solution_to_device_values(solution)
        
        # 计算每个活跃用户的综合满意度
        satisfactions = {}
        for user_id in self.active_users:
            user = self.users[user_id]
            user_satisfactions = []

            perceived = self.compute_user_perceived_metrics(user_id, device_values)
            for metric, actual_value in perceived.items():
                metric_min, metric_max = self._metric_range(metric)
                # 中文注释：构造“虚拟指标设备”复用已有满意度函数，不改 NSGA-II 主框架
                # 即优化变量仍是每个设备的输出值，但评估时先映射为“用户感知指标”再算满意度
                virtual_device = Device(
                    name=metric,
                    range_min=metric_min,
                    range_max=metric_max,
                    unit="",
                    priority=1.0,
                    device_type=metric,
                )
                sat = user.calculate_satisfaction(actual_value, virtual_device)
                user_satisfactions.append(sat)
            
            # 使用几何平均计算综合满意度
            if user_satisfactions:
                combined_sat = np.exp(np.mean(np.log(np.clip(user_satisfactions, 1e-10, 1.0))))
            else:
                combined_sat = 0.0
            
            satisfactions[user_id] = combined_sat
        
        return satisfactions
    
    def evaluate_solution_vector(self, solution: np.ndarray) -> np.ndarray:
        """评估解决方案，返回满意度向量（用于优化算法）"""
        satisfactions = self.evaluate_solution(solution)
        # 按活跃用户顺序返回满意度向量
        return np.array([satisfactions[user_id] for user_id in self.active_users])
    
    def get_active_user_ids(self) -> List[str]:
        """获取活跃用户ID列表"""
        return self.active_users.copy()
    
    def get_user_count(self) -> int:
        """获取活跃用户数量"""
        return len(self.active_users)
    
    def get_device_count(self) -> int:
        """获取设备数量"""
        return len(self.device_list)
    
    def get_solution_dimension(self) -> int:
        """获取解决方案维度（设备数量）"""
        return len(self.device_list)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'scenario_name': self.scenario_name,
            'description': self.description,
            'devices': [device.to_dict() for device in self.devices.values()],
            'users': [user.to_dict() for user in self.users.values()],
            'active_users': self.active_users,
            'ambient_state': self.ambient_state,
            'perception_settings': self.perception_settings,
        }
    
    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'DynamicScenario':
        """从配置字典创建场景"""
        devices = [Device.from_dict(device_data) for device_data in config['devices']]
        users = [User.from_dict(user_data) for user_data in config['users']]
        
        return cls(
            scenario_name=config['scenario_name'],
            devices=devices,
            users=users,
            description=config.get('description', ''),
            ambient_state=config.get('ambient_state'),
            perception_settings=config.get('perception_settings'),
        )
    
    def __repr__(self):
        return (f"DynamicScenario(name={self.scenario_name}, "
                f"devices={len(self.device_list)}, "
                f"users={len(self.users)}, "
                f"active={len(self.active_users)})")