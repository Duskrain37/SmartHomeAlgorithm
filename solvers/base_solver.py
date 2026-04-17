"""求解器抽象基类（统一接口层）。

职责与处理步骤：
1) 规定统一的 solve(scenario) 抽象接口，保证算法可插拔。
2) 提供统一结果封装：solution/satisfactions/avg/min/user_count。
3) 由子类负责“如何搜索最优解”，基类负责“如何标准化输出”。
4) 使 runner 与可视化模块无需关心算法实现细节即可统一评估。

该文件不实现具体优化算法，而是实现算法框架的工程契约层。

参考文献：
- Gamma, E., et al. (1994). Design Patterns (Strategy/Template Method).
    https://doi.org/10.5555/186897
- Martin, R. C. (2000). Design Principles and Design Patterns.
    https://web.archive.org/web/20231010165136/http://www.objectmentor.com/resources/articles/Principles_and_Patterns.pdf
- Fowler, M. (2002). Patterns of Enterprise Application Architecture.
    https://martinfowler.com/books/eaa.html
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
