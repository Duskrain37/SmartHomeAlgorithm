"""简单平均法求解器。

核心思想：对每个设备收集所有活跃用户偏好并取平均，作为最终控制值。
优点是实现简单、速度快；缺点是无法显式处理用户冲突与公平性权衡。
"""

import numpy as np
from typing import Dict, Any
from core.scenario import DynamicScenario
from solvers.base_solver import BaseSolver

class SimpleAverageSolver(BaseSolver):
    """简单平均法求解器"""
    
    def __init__(self):
        super().__init__("简单取平均")
    
    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        devices = scenario.get_devices()
        active_users = scenario.get_active_users()
        
        solution = []
        for device_name in devices:
            # 计算所有活跃用户对该设备偏好的平均值
            preferences = []
            for user_id in active_users:
                # 中文注释：优先按设备名读取，取不到时按设备类型指标（light/sound/temperature/humidity）读取
                pref = scenario.get_preference_for_device(user_id, device_name)
                if pref is not None:
                    preferences.append(pref)
            
            if preferences:
                avg = np.mean(preferences)
                device = scenario.get_device(device_name)
                avg = device.clip_value(avg)
                solution.append(avg)
            else:
                # 没有用户偏好，使用默认值
                device = scenario.get_device(device_name)
                solution.append((device.range_min + device.range_max) / 2)
        
        solution = np.array(solution)
        satisfactions = scenario.evaluate_solution(solution)
        
        return self._format_result(solution, satisfactions, self.name)