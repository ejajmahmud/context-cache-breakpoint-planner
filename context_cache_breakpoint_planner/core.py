"""Dynamic-programming optimizer for LLM prompt cache breakpoint placement."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


class CachePlannerError(ValueError):
    """Raised when prompt segments or cache provider constraints are invalid."""


@dataclass(frozen=True)
class PromptSegment:
    """Represents a contiguous prompt block with token size and turn volatility."""

    segment_id: str
    kind: str
    token_count: int
    volatility: float = 0.0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.segment_id or not isinstance(self.segment_id, str):
            raise CachePlannerError("segment_id must be a non-empty string")
        if not self.kind or not isinstance(self.kind, str):
            raise CachePlannerError("kind must be a non-empty string")
        if self.token_count < 0:
            raise CachePlannerError(f"token_count must be >= 0 for {self.segment_id}")
        if not (0.0 <= self.volatility <= 1.0):
            raise CachePlannerError(f"volatility must be in [0.0, 1.0] for {self.segment_id}")

    @property
    def stability(self) -> float:
        """Per-turn survival probability of this segment remaining unchanged."""
        return 1.0 - self.volatility


@dataclass(frozen=True)
class ProviderCacheProfile:
    """Provider-specific KV-cache constraints and pricing multipliers."""

    provider_name: str = "generic-kv-cache"
    min_tokens_per_breakpoint: int = 1024
    min_increment_tokens: int = 512
    max_breakpoints: int = 4
    cache_read_multiplier: float = 0.10
    cache_write_multiplier: float = 1.25

    def __post_init__(self) -> None:
        if self.min_tokens_per_breakpoint < 1:
            raise CachePlannerError("min_tokens_per_breakpoint must be >= 1")
        if self.min_increment_tokens < 1:
            raise CachePlannerError("min_increment_tokens must be >= 1")
        if self.max_breakpoints < 1:
            raise CachePlannerError("max_breakpoints must be >= 1")
        if not (0.0 <= self.cache_read_multiplier < 1.0):
            raise CachePlannerError("cache_read_multiplier must be in [0.0, 1.0)")
        if self.cache_write_multiplier < 1.0:
            raise CachePlannerError("cache_write_multiplier must be >= 1.0")


@dataclass(frozen=True)
class CacheBlock:
    """A single prefix segment slice terminating at a cache breakpoint."""

    breakpoint_index: int
    segment_id: str
    start_index: int
    end_index: int
    block_tokens: int
    cumulative_prefix_tokens: int
    prefix_stability: float
    expected_hit_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "breakpoint_index": self.breakpoint_index,
            "segment_id": self.segment_id,
            "start_index": self.start_index,
            "end_index": self.end_index,
            "block_tokens": self.block_tokens,
            "cumulative_prefix_tokens": self.cumulative_prefix_tokens,
            "prefix_stability": round(self.prefix_stability, 6),
            "expected_hit_ratio": round(self.expected_hit_ratio, 6),
        }


@dataclass(frozen=True)
class TurnSimulationResult:
    """Outcome of simulating multi-turn KV-cache reads/writes for a breakpoint set."""

    turns: int
    total_uncached_tokens: int
    total_effective_cost_tokens: float
    cached_read_tokens: int
    cache_write_tokens: int
    net_savings_tokens: float
    savings_ratio: float
    estimated_hit_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turns": self.turns,
            "total_uncached_tokens": self.total_uncached_tokens,
            "total_effective_cost_tokens": round(self.total_effective_cost_tokens, 3),
            "cached_read_tokens": self.cached_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "net_savings_tokens": round(self.net_savings_tokens, 3),
            "savings_ratio": round(self.savings_ratio, 6),
            "estimated_hit_ratio": round(self.estimated_hit_ratio, 6),
        }


@dataclass(frozen=True)
class BreakpointPlan:
    """Optimal cache breakpoint plan with per-block breakdown and cost projections."""

    provider_name: str
    total_tokens: int
    expected_turns: int
    breakpoint_indices: Tuple[int, ...]
    breakpoint_segment_ids: Tuple[str, ...]
    blocks: Tuple[CacheBlock, ...]
    estimated_hit_ratio: float
    baseline_cost_tokens: float
    optimized_cost_tokens: float
    net_savings_tokens: float
    savings_ratio: float
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_name": self.provider_name,
            "total_tokens": self.total_tokens,
            "expected_turns": self.expected_turns,
            "breakpoint_indices": list(self.breakpoint_indices),
            "breakpoint_segment_ids": list(self.breakpoint_segment_ids),
            "blocks": [b.to_dict() for b in self.blocks],
            "estimated_hit_ratio": round(self.estimated_hit_ratio, 6),
            "baseline_cost_tokens": round(self.baseline_cost_tokens, 3),
            "optimized_cost_tokens": round(self.optimized_cost_tokens, 3),
            "net_savings_tokens": round(self.net_savings_tokens, 3),
            "savings_ratio": round(self.savings_ratio, 6),
            "warnings": list(self.warnings),
        }


def _expected_hit_fraction(prefix_stability: float, expected_turns: int) -> float:
    """Compute average cache-hit probability across turns 2..N for a prefix."""
    if expected_turns <= 1:
        return 0.0
    if prefix_stability <= 0.0:
        return 0.0
    if prefix_stability >= 1.0:
        return 1.0
    # Average survival over turns t = 1..(expected_turns - 1) after turn 0 write
    total = sum(prefix_stability ** t for t in range(1, expected_turns))
    return total / float(expected_turns - 1)


def estimate_kv_hit_ratio(
    segments: Sequence[PromptSegment],
    breakpoint_indices: Sequence[int],
    expected_turns: int = 5,
) -> float:
    """Estimate expected KV-cache token hit ratio across turns 2..N."""
    if not segments:
        return 0.0
    total_tokens = sum(seg.token_count for seg in segments)
    if total_tokens == 0 or expected_turns <= 1:
        return 0.0
    sorted_bps = sorted(set(breakpoint_indices))
    if not sorted_bps:
        return 0.0

    prefix_stab = 1.0
    prefix_tokens = 0
    weighted_hits = 0.0
    prev_end = -1
    for bp in sorted_bps:
        if bp < 0 or bp >= len(segments):
            raise CachePlannerError(f"Breakpoint index out of range: {bp}")
        block_tokens = 0
        for idx in range(prev_end + 1, bp + 1):
            seg = segments[idx]
            block_tokens += seg.token_count
            prefix_tokens += seg.token_count
            prefix_stab *= seg.stability
        hit_frac = _expected_hit_fraction(prefix_stab, expected_turns)
        weighted_hits += block_tokens * hit_frac
        prev_end = bp

    return max(0.0, min(1.0, weighted_hits / float(total_tokens)))


def _evaluate_block_net_savings(
    block_tokens: int,
    prefix_stability: float,
    expected_turns: int,
    profile: ProviderCacheProfile,
) -> float:
    """Net token-cost savings across expected_turns for adding a cache block."""
    if block_tokens <= 0 or expected_turns <= 1:
        return 0.0
    # On turn 0 we pay write premium; on subsequent turns, hits pay read_multiplier,
    # misses pay write_multiplier (or uncached 1.0) vs baseline 1.0 per turn.
    write_overhead = (profile.cache_write_multiplier - 1.0) * block_tokens
    subsequent_turns = expected_turns - 1
    hit_frac = _expected_hit_fraction(prefix_stability, expected_turns)
    per_turn_hit_saving = (1.0 - profile.cache_read_multiplier) * block_tokens
    per_turn_miss_penalty = (profile.cache_write_multiplier - 1.0) * block_tokens * (1.0 - prefix_stability)
    gross_savings = subsequent_turns * (hit_frac * per_turn_hit_saving - (1.0 - hit_frac) * per_turn_miss_penalty)
    return gross_savings - write_overhead


def plan_cache_breakpoints(
    segments: Sequence[PromptSegment],
    profile: Optional[ProviderCacheProfile] = None,
    expected_turns: int = 5,
) -> BreakpointPlan:
    """Find optimal cache breakpoint positions via constrained dynamic programming."""
    if profile is None:
        profile = ProviderCacheProfile()
    if not segments:
        raise CachePlannerError("segments must not be empty")
    if expected_turns < 1:
        raise CachePlannerError("expected_turns must be >= 1")

    seen_ids = set()
    for seg in segments:
        if seg.segment_id in seen_ids:
            raise CachePlannerError(f"Duplicate segment_id: {seg.segment_id}")
        seen_ids.add(seg.segment_id)

    n = len(segments)
    cum_tokens: List[int] = []
    cum_stab: List[float] = []
    t_acc = 0
    s_acc = 1.0
    for seg in segments:
        t_acc += seg.token_count
        s_acc *= seg.stability
        cum_tokens.append(t_acc)
        cum_stab.append(s_acc)

    total_tokens = cum_tokens[-1]
    baseline_cost = float(total_tokens * expected_turns)
    warnings: List[str] = []

    if total_tokens < profile.min_tokens_per_breakpoint:
        warnings.append(
            f"Total prompt tokens ({total_tokens}) below provider minimum ({profile.min_tokens_per_breakpoint}); no breakpoints placed."
        )
        return BreakpointPlan(
            provider_name=profile.provider_name,
            total_tokens=total_tokens,
            expected_turns=expected_turns,
            breakpoint_indices=(),
            breakpoint_segment_ids=(),
            blocks=(),
            estimated_hit_ratio=0.0,
            baseline_cost_tokens=baseline_cost,
            optimized_cost_tokens=baseline_cost,
            net_savings_tokens=0.0,
            savings_ratio=0.0,
            warnings=tuple(warnings),
        )

    # DP state: dp[k][i] = (best_savings, prev_idx) for placing k-th breakpoint at segment i
    # 0-based segment indices; k from 1..max_breakpoints
    max_k = min(profile.max_breakpoints, n)
    best_savings = 0.0
    best_chain: List[int] = []

    dp: List[Dict[int, Tuple[float, Optional[int]]]] = [{} for _ in range(max_k + 1)]

    for i in range(n):
        if cum_tokens[i] >= profile.min_tokens_per_breakpoint:
            gain = _evaluate_block_net_savings(cum_tokens[i], cum_stab[i], expected_turns, profile)
            if segments[i].pinned:
                gain += 1e-3  # deterministic tie-break preference for pinned boundaries
            if gain > 0.0 or segments[i].pinned:
                dp[1][i] = (gain, None)
                if gain > best_savings:
                    best_savings = gain
                    best_chain = [i]

    for k in range(2, max_k + 1):
        prev_layer = dp[k - 1]
        if not prev_layer:
            break
        for i in range(k - 1, n):
            best_i_val: Optional[Tuple[float, Optional[int]]] = None
            for p_idx, (p_gain, _) in prev_layer.items():
                if p_idx >= i:
                    continue
                delta_tokens = cum_tokens[i] - cum_tokens[p_idx]
                if delta_tokens < profile.min_increment_tokens:
                    continue
                block_gain = _evaluate_block_net_savings(delta_tokens, cum_stab[i], expected_turns, profile)
                if segments[i].pinned:
                    block_gain += 1e-3
                if block_gain <= 0.0 and not segments[i].pinned:
                    continue
                cand_total = p_gain + block_gain
                if best_i_val is None or cand_total > best_i_val[0]:
                    best_i_val = (cand_total, p_idx)
            if best_i_val is not None:
                dp[k][i] = best_i_val
                if best_i_val[0] > best_savings:
                    best_savings = best_i_val[0]
                    # reconstruct
                    chain = [i]
                    cur_layer = k
                    cur_idx = i
                    while cur_layer > 1:
                        _, prev_p = dp[cur_layer][cur_idx]
                        if prev_p is None:
                            break
                        chain.append(prev_p)
                        cur_idx = prev_p
                        cur_layer -= 1
                    chain.reverse()
                    best_chain = chain

    # Include pinned segments if feasible and none selected yet
    if not best_chain:
        for i, seg in enumerate(segments):
            if seg.pinned and cum_tokens[i] >= profile.min_tokens_per_breakpoint:
                best_chain = [i]
                break

    blocks: List[CacheBlock] = []
    prev_end = -1
    prev_cum = 0
    for bp_idx in best_chain:
        block_tokens = cum_tokens[bp_idx] - prev_cum
        hit_frac = _expected_hit_fraction(cum_stab[bp_idx], expected_turns)
        blocks.append(
            CacheBlock(
                breakpoint_index=bp_idx,
                segment_id=segments[bp_idx].segment_id,
                start_index=prev_end + 1,
                end_index=bp_idx,
                block_tokens=block_tokens,
                cumulative_prefix_tokens=cum_tokens[bp_idx],
                prefix_stability=cum_stab[bp_idx],
                expected_hit_ratio=hit_frac,
            )
        )
        prev_end = bp_idx
        prev_cum = cum_tokens[bp_idx]

    sim = simulate_multi_turn_savings(segments, best_chain, turns=expected_turns, profile=profile)
    if not best_chain:
        warnings.append("No breakpoint yielded positive net savings for the given turn count and volatilities.")

    return BreakpointPlan(
        provider_name=profile.provider_name,
        total_tokens=total_tokens,
        expected_turns=expected_turns,
        breakpoint_indices=tuple(best_chain),
        breakpoint_segment_ids=tuple(segments[i].segment_id for i in best_chain),
        blocks=tuple(blocks),
        estimated_hit_ratio=sim.estimated_hit_ratio,
        baseline_cost_tokens=float(sim.total_uncached_tokens),
        optimized_cost_tokens=sim.total_effective_cost_tokens,
        net_savings_tokens=sim.net_savings_tokens,
        savings_ratio=sim.savings_ratio,
        warnings=tuple(warnings),
    )


def simulate_multi_turn_savings(
    segments: Sequence[PromptSegment],
    breakpoint_indices: Sequence[int],
    turns: int = 5,
    profile: Optional[ProviderCacheProfile] = None,
) -> TurnSimulationResult:
    """Simulate expected token billing across turns for given breakpoints."""
    if profile is None:
        profile = ProviderCacheProfile()
    if not segments:
        raise CachePlannerError("segments must not be empty")
    if turns < 1:
        raise CachePlannerError("turns must be >= 1")

    sorted_bps = sorted(set(breakpoint_indices))
    total_tokens = sum(seg.token_count for seg in segments)
    total_uncached = total_tokens * turns

    if not sorted_bps or total_tokens == 0:
        return TurnSimulationResult(
            turns=turns,
            total_uncached_tokens=total_uncached,
            total_effective_cost_tokens=float(total_uncached),
            cached_read_tokens=0,
            cache_write_tokens=0,
            net_savings_tokens=0.0,
            savings_ratio=0.0,
            estimated_hit_ratio=0.0,
        )

    cum_tokens: List[int] = []
    cum_stab: List[float] = []
    t_acc = 0
    s_acc = 1.0
    for seg in segments:
        t_acc += seg.token_count
        s_acc *= seg.stability
        cum_tokens.append(t_acc)
        cum_stab.append(s_acc)

    last_bp = sorted_bps[-1]
    if last_bp < 0 or last_bp >= len(segments):
        raise CachePlannerError(f"Breakpoint index out of range: {last_bp}")

    uncached_tail_tokens = total_tokens - cum_tokens[last_bp]
    expected_cost = float(uncached_tail_tokens * turns)
    expected_read_tokens = 0.0
    expected_write_tokens = 0.0

    prev_cum = 0
    for bp in sorted_bps:
        block_tokens = cum_tokens[bp] - prev_cum
        stab = cum_stab[bp]
        # Turn 0: initial write
        expected_write_tokens += block_tokens
        expected_cost += block_tokens * profile.cache_write_multiplier
        # Subsequent turns
        if turns > 1:
            hit_frac = _expected_hit_fraction(stab, turns)
            hit_turns = (turns - 1) * hit_frac
            miss_turns = (turns - 1) * (1.0 - hit_frac)
            expected_read_tokens += hit_turns * block_tokens
            expected_write_tokens += miss_turns * block_tokens
            expected_cost += hit_turns * block_tokens * profile.cache_read_multiplier
            expected_cost += miss_turns * block_tokens * profile.cache_write_multiplier
        prev_cum = cum_tokens[bp]

    net_savings = float(total_uncached) - expected_cost
    savings_ratio = net_savings / float(total_uncached) if total_uncached > 0 else 0.0
    hit_ratio = estimate_kv_hit_ratio(segments, sorted_bps, expected_turns=turns)

    return TurnSimulationResult(
        turns=turns,
        total_uncached_tokens=total_uncached,
        total_effective_cost_tokens=expected_cost,
        cached_read_tokens=int(round(expected_read_tokens)),
        cache_write_tokens=int(round(expected_write_tokens)),
        net_savings_tokens=net_savings,
        savings_ratio=savings_ratio,
        estimated_hit_ratio=hit_ratio,
    )


def plan_from_payload(payload: Dict[str, Any]) -> BreakpointPlan:
    """Build segments and provider profile from a JSON-serializable dict payload."""
    if not isinstance(payload, dict):
        raise CachePlannerError("Input payload must be a JSON object")
    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise CachePlannerError("Payload must include a non-empty 'segments' list")

    segments = [
        PromptSegment(
            segment_id=str(item["segment_id"]),
            kind=str(item.get("kind", "context")),
            token_count=int(item["token_count"]),
            volatility=float(item.get("volatility", 0.0)),
            pinned=bool(item.get("pinned", False)),
        )
        for item in raw_segments
    ]
    raw_profile = payload.get("profile", {})
    if not isinstance(raw_profile, dict):
        raise CachePlannerError("'profile' must be a JSON object")
    profile = ProviderCacheProfile(
        provider_name=str(raw_profile.get("provider_name", "generic-kv-cache")),
        min_tokens_per_breakpoint=int(raw_profile.get("min_tokens_per_breakpoint", 1024)),
        min_increment_tokens=int(raw_profile.get("min_increment_tokens", 512)),
        max_breakpoints=int(raw_profile.get("max_breakpoints", 4)),
        cache_read_multiplier=float(raw_profile.get("cache_read_multiplier", 0.10)),
        cache_write_multiplier=float(raw_profile.get("cache_write_multiplier", 1.25)),
    )
    expected_turns = int(payload.get("expected_turns", 5))
    return plan_cache_breakpoints(segments, profile=profile, expected_turns=expected_turns)
