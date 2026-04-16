"""优先级法求解器。

核心思想：先按用户权重选出最高优先级用户，再尽量满足该用户的设备偏好。
适用于强调关键用户保障的场景，但可能牺牲整体平均满意度和公平性。
"""

import numpy as np
from typing import Dict, Any
from core.scenario import DynamicScenario
from solvers.base_solver import BaseSolver

class PrioritySolver(BaseSolver):
    """优先级法求解器（优先满足权重最高的用户）"""
    
    def __init__(self):
        super().__init__("优先级法")
    
    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        devices = scenario.get_devices()
        active_users = scenario.get_active_users()
        
        # 找出权重最高的用户
        if not active_users:
            return self._empty_solution(scenario)
        
        # 按权重排序，选择权重最高的用户
        user_weights = [(user_id, scenario.get_user(user_id).weight) 
                        for user_id in active_users]
        top_user = max(user_weights, key=lambda x: x[1])[0]
        
        solution = []
        for device_name in devices:
            # 中文注释：优先用户对设备类型的偏好会自动映射到同类多设备
            pref = scenario.get_preference_for_device(top_user, device_name)
            if pref is not None:
                device = scenario.get_device(device_name)
                pref = device.clip_value(pref)
                solution.append(pref)
            else:
                # 用户没有该设备偏好，使用默认值
                device = scenario.get_device(device_name)
                solution.append((device.range_min + device.range_max) / 2)
        
        solution = np.array(solution)
        satisfactions = scenario.evaluate_solution(solution)
        
        return self._format_result(solution, satisfactions, self.name)
    
    def _empty_solution(self, scenario: DynamicScenario) -> Dict[str, Any]:
        """处理没有活跃用户的情况"""
        devices = scenario.get_devices()
        solution = []
        for device_name in devices:
            device = scenario.get_device(device_name)
            solution.append((device.range_min + device.range_max) / 2)
        
        return self._format_result(np.array(solution), {}, self.name)