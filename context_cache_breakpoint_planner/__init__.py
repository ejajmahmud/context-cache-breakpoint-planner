"""Context Cache Breakpoint Planner for multi-turn LLM prompt KV-caching."""
from .core import (
    BreakpointPlan,
    CacheBlock,
    CachePlannerError,
    PromptSegment,
    ProviderCacheProfile,
    TurnSimulationResult,
    estimate_kv_hit_ratio,
    plan_cache_breakpoints,
    simulate_multi_turn_savings,
)

__version__ = "0.1.0"
__all__ = [
    "BreakpointPlan",
    "CacheBlock",
    "CachePlannerError",
    "PromptSegment",
    "ProviderCacheProfile",
    "TurnSimulationResult",
    "estimate_kv_hit_ratio",
    "plan_cache_breakpoints",
    "simulate_multi_turn_savings",
]
