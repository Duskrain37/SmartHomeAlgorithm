from typing import Tuple, Dict, Any, Optional
import numpy as np

class Device:
    """设备抽象类"""
    
    def __init__(
        self,
        name: str,
        range_min: float,
        range_max: float,
        unit: str = "",
        priority: float = 1.0,
        device_type: Optional[str] = None,
        position: Optional[Tuple[float, float, float]] = None,
        effect_strength: float = 1.0,
    ):
        self.name = name
        self.range_min = range_min
        self.range_max = range_max
        self.unit = unit
        self.priority = priority
        # 设备类型用于把多设备映射到同一感知指标（如多个灯都映射到 light）
        self.device_type = (device_type or self._infer_type(name)).lower()
        # 三维坐标用于距离加权
        self.position = tuple(position) if position is not None else (0.0, 0.0, 0.0)
        # 设备性能系数（同类型设备能力可不同）
        self.effect_strength = float(effect_strength)

    @staticmethod
    def _infer_type(name: str) -> str:
        lowered = str(name).lower()
        if "light" in lowered or "lamp" in lowered:
            return "light"
        if "volume" in lowered or "sound" in lowered or "speaker" in lowered:
            return "sound"
        if "temp" in lowered or "ac" in lowered or "aircon" in lowered:
            return "temperature"
        if "humid" in lowered:
            return "humidity"
        return lowered
        
    @property
    def range_size(self) -> float:
        """设备值范围大小"""
        return self.range_max - self.range_min
    
    @property
    def range(self) -> Tuple[float, float]:
        """设备值范围"""
        return (self.range_min, self.range_max)
    
    def clip_value(self, value: float) -> float:
        """将设备值裁剪到有效范围内"""
        return np.clip(value, self.range_min, self.range_max)
    
    def normalize_value(self, value: float) -> float:
        """归一化设备值到[0,1]范围"""
        return (value - self.range_min) / self.range_size
    
    def denormalize_value(self, normalized: float) -> float:
        """将归一化值转换回实际值"""
        return self.range_min + normalized * self.range_size
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'name': self.name,
            'range_min': self.range_min,
            'range_max': self.range_max,
            'unit': self.unit,
            'priority': self.priority,
            'device_type': self.device_type,
            'position': list(self.position),
            'effect_strength': self.effect_strength,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Device':
        """从字典创建设备对象"""
        pos = data.get('position', [0.0, 0.0, 0.0])
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            pos = [0.0, 0.0, 0.0]

        return cls(
            name=data['name'],
            range_min=data['range_min'],
            range_max=data['range_max'],
            unit=data.get('unit', ''),
            priority=data.get('priority', 1.0),
            device_type=data.get('device_type'),
            position=(float(pos[0]), float(pos[1]), float(pos[2])),
            effect_strength=float(data.get('effect_strength', 1.0)),
        )
    
    def __repr__(self):
        return f"Device(name={self.name}, range=[{self.range_min}, {self.range_max}], priority={self.priority})"