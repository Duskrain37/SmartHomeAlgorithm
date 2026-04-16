from typing import Dict, Any, Optional, Tuple

import numpy as np

from core.device import Device


class User:
    """用户抽象类"""

    def __init__(
        self,
        user_id: str,
        preferences: Dict[str, float],
        sensitivity: float = 2.0,
        weight: float = 1.0,
        role: str = "default",
        active: bool = True,
        position: Optional[Tuple[float, float, float]] = None,
    ):
        self.user_id = user_id
        self.preferences = preferences.copy()
        self.sensitivity = sensitivity
        self.weight = weight
        self.role = role
        self.active = active
        # 用户三维坐标，用于计算和设备的距离
        self.position = tuple(position) if position is not None else (0.0, 0.0, 0.0)

    def _preference_aliases(self, device_name: str):
        lowered = str(device_name).lower()
        aliases = [device_name, lowered]
        if lowered == "volume":
            aliases.extend(["sound", "speaker"])
        if lowered == "sound":
            aliases.extend(["volume", "speaker"])
        if lowered == "speaker":
            aliases.extend(["sound", "volume"])
        if lowered.startswith("light"):
            aliases.append("light")
        if lowered.startswith("speaker"):
            aliases.extend(["sound", "volume"])
        if lowered.startswith("ac"):
            aliases.extend(["temperature", "temp"])
        if lowered.startswith("humid"):
            aliases.append("humidity")
        return aliases

    def get_preference(self, device_name: str) -> float:
        """获取用户对指定设备的偏好值"""
        for key in self._preference_aliases(device_name):
            if key in self.preferences:
                return self.preferences[key]
        return None

    def set_preference(self, device_name: str, value: float):
        """设置用户对指定设备的偏好"""
        self.preferences[device_name] = value

    def set_active(self, active: bool):
        """设置用户活跃状态"""
        self.active = active

    def get_worst_value(self, device: Device) -> float:
        """计算用户在某设备上的最差值"""
        ideal = self.get_preference(device.name)
        if ideal is None:
            return device.range_min

        if device.name == "temperature":
            return device.range_max if ideal <= 24 else device.range_min
        if device.name in ["light", "volume", "sound"]:
            return device.range_max if ideal <= 50 else device.range_min

        dist_to_min = abs(ideal - device.range_min)
        dist_to_max = abs(ideal - device.range_max)
        return device.range_max if dist_to_min < dist_to_max else device.range_min

    def calculate_raw_satisfaction(self, actual_value: float, device: Device) -> float:
        """原始满意度（参数按新模型更新）"""
        ideal = self.get_preference(device.name)
        if ideal is None:
            return 0.5

        normalized_deviation = abs(actual_value - ideal) / device.range_size

        # 新模型参数
        k = 0.6 * (self.sensitivity + 1.0)
        satisfaction = max(0.0, 1 - k * normalized_deviation, 0.3 - self.sensitivity * 0.1)
        return satisfaction

    def calculate_satisfaction(self, actual_value: float, device: Device) -> float:
        """改进满意度（舒适度 + Prospect Theory S形）"""
        raw_satisfaction = self.calculate_raw_satisfaction(actual_value, device)

        # 保留最差值计算，便于后续扩展；当前新参数口径中不直接用于 comfort
        worst_value = self.get_worst_value(device)
        _ = self.calculate_raw_satisfaction(worst_value, device)

        bias = self.sensitivity / 4.0

        # 新模型口径：以0为舒适度基线
        comfort = max(0.0, raw_satisfaction - 0.0)
        regret = max(0.0, 1.0 - raw_satisfaction)
        alpha = 0.7 - 0.3 * bias
        weighted_net_comfort = alpha * comfort - (1 - alpha) * regret

        base_satisfaction = (
            raw_satisfaction * (1 - alpha)
            + comfort * alpha
            + alpha * alpha * weighted_net_comfort
        )

        def s_shaped_transform(satisfaction: float, sensitivity_param: float) -> float:
            mapped_value = 2 * (satisfaction - 0.5)
            curvature = 0.03 + sensitivity_param * 0.01

            # 新模型参数：固定损失厌恶系数
            lambda_val = 2.25

            if mapped_value >= 0:
                transformed = mapped_value ** (0.88 + curvature)
            else:
                transformed = -lambda_val * (abs(mapped_value) ** (0.88 + curvature))

            # 新模型参数：tanh 强度 2.0
            return 0.5 + 0.5 * np.tanh(transformed * 2.0)

        final_satisfaction = s_shaped_transform(base_satisfaction, self.sensitivity)
        return min(max(final_satisfaction, 0.0), 1.0)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            # 同时保留 id 与 user_id，兼容不同版本配置/调用方
            "id": self.user_id,
            "user_id": self.user_id,
            "role": self.role,
            "preferences": self.preferences,
            "sensitivity": self.sensitivity,
            "weight": self.weight,
            "active": self.active,
            "position": list(self.position),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "User":
        """从字典创建用户对象"""
        user_id = data.get("user_id") or data.get("id")
        if not user_id:
            raise KeyError("缺少用户标识字段: 需要 'id' 或 'user_id'")

        pos = data.get("position", [0.0, 0.0, 0.0])
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            pos = [0.0, 0.0, 0.0]

        return cls(
            user_id=user_id,
            preferences=data["preferences"],
            sensitivity=data.get("sensitivity", 2.0),
            weight=data.get("weight", 1.0),
            role=data.get("role", "default"),
            active=data.get("active", True),
            position=(float(pos[0]), float(pos[1]), float(pos[2])),
        )

    def __repr__(self):
        return (
            f"User(id={self.user_id}, role={self.role}, active={self.active}, "
            f"sensitivity={self.sensitivity})"
        )
