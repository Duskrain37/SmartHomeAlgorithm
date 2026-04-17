"""简单平均法求解器（Simple Averaging Baseline）。

原理与计算步骤：
1) 对每个设备 d 收集所有活跃用户的偏好值 p_{u,d}。
2) 计算设备控制值 x_d = mean_u(p_{u,d})。
3) 将 x_d 裁剪到设备物理范围 [l_d, h_d]（防止越界）。
4) 若该设备没有任何偏好输入，则回退为中点 (l_d + h_d)/2。
5) 用场景评价函数得到每位用户满意度并汇总均值/最差值。

该方法是低成本基线，主要用于对照复杂优化算法在公平性与冲突处理上的提升幅度。

参考文献：
- Clemen, R. T. (1989). Combining forecasts: A review and annotated bibliography.
    https://doi.org/10.1016/0169-2070(89)90012-5
- Genest, C., & Zidek, J. V. (1986). Combining probability distributions: A critique and bibliography.
    https://doi.org/10.1214/ss/1177013818
- Karsu, O., & Morton, A. (2015). Inequity averse optimization in operational research.
    https://doi.org/10.1016/j.ejor.2015.03.001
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