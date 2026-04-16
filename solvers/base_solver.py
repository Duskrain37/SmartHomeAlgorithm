"""求解器抽象基类。

定义统一的求解接口与结果格式，保证不同算法可被同一运行管线调度与评估。
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import numpy as np
from core.scenario import DynamicScenario

class BaseSolver(ABC):
    """求解器基类"""
    
    def __init__(self, name: str = "BaseSolver"):
        self.name = name
    
    @abstractmethod
    def solve(self, scenario: DynamicScenario) -> Dict[str, Any]:
        """求解场景冲突问题"""
        pass
    
    def _format_result(self, solution: np.ndarray, 
                       satisfactions: Dict[str, float],
                       method: str) -> Dict[str, Any]:
        """格式化求解结果"""
        if satisfactions:
            values = list(satisfactions.values())
            avg_satisfaction = float(np.mean(values))
            min_satisfaction = float(np.min(values))
        else:
            avg_satisfaction = 0.0
            min_satisfaction = 0.0
        
        return {
            'method': method,
            'solution': solution.tolist() if isinstance(solution, np.ndarray) else solution,
            'satisfactions': satisfactions,
            'avg_satisfaction': avg_satisfaction,
            'min_satisfaction': min_satisfaction,
            'user_count': len(satisfactions)
        }
