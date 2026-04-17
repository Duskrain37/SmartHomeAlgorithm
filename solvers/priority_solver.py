"""优先级法求解器（Priority-first Heuristic）。

原理与计算步骤：
1) 从活跃用户集合中读取权重 w_u，选择权重最高用户 u* = argmax_u w_u。
2) 对每个设备 d，优先采用 u* 的偏好值 p_{u*,d} 作为控制值 x_d。
3) 若 p_{u*,d} 缺失，则回退到设备中点 (l_d + h_d)/2。
4) 对 x_d 做边界裁剪 x_d <- clip(x_d, l_d, h_d)。
5) 评估全体用户满意度，形成“关键用户优先”下的系统结果。

该方法常用于服务等级差异明显的策略场景，可解释性强但公平性风险较高。

参考文献：
- Saaty, T. L. (1980). The Analytic Hierarchy Process.
    https://doi.org/10.1007/978-1-4613-2801-1
- Yager, R. R. (1988). On ordered weighted averaging aggregation operators.
    https://doi.org/10.1109/21.87068
- Karsu, O., & Morton, A. (2015). Inequity averse optimization in operational research.
    https://doi.org/10.1016/j.ejor.2015.03.001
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