from typing import List, Dict, Any, Optional
import numpy as np
from core.device import Device
from core.user import User

class DynamicScenario:
    """动态场景管理类"""
    
    def __init__(self, scenario_name: str, devices: List[Device], 
                 users: List[User], description: str = ""):
        self.scenario_name = scenario_name
        self.description = description
        self.devices = {device.name: device for device in devices}
        self.users = {user.user_id: user for user in users}
        self.active_users = [user.user_id for user in users if user.active]
        
        # 设备顺序列表（用于向量化操作）
        self.device_list = list(self.devices.keys())
        
        # 预计算用户权重（用于加权满意度）
        self.user_weights = {user_id: self.users[user_id].weight 
                            for user_id in self.active_users}
    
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
        
        # 构建设备值字典
        device_values = {}
        for i, device_name in enumerate(self.device_list):
            device_values[device_name] = solution[i]
        
        # 计算每个活跃用户的综合满意度
        satisfactions = {}
        for user_id in self.active_users:
            user = self.users[user_id]
            user_satisfactions = []
            
            for device_name in self.device_list:
                actual_value = device_values[device_name]
                device = self.devices[device_name]
                sat = user.calculate_satisfaction(actual_value, device)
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
            'active_users': self.active_users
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
            description=config.get('description', '')
        )
    
    def __repr__(self):
        return (f"DynamicScenario(name={self.scenario_name}, "
                f"devices={len(self.device_list)}, "
                f"users={len(self.users)}, "
                f"active={len(self.active_users)})")