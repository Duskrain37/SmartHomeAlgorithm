"""Compatibility shim.

This module is kept for backward compatibility.
New code should import from src.pipeline.runner.
"""

from src.pipeline.runner import (  # noqa: F401
    DEFAULT_RUN_SETTINGS,
    DEFAULT_SOLVER_SETTINGS,
    ScenarioRunner,
    run_comprehensive_comparison,
)
