import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from context_cache_breakpoint_planner import (
    CachePlannerError,
    PromptSegment,
    ProviderCacheProfile,
    estimate_kv_hit_ratio,
    plan_cache_breakpoints,
    simulate_multi_turn_savings,
)
from context_cache_breakpoint_planner.cli import main


class TestContextCacheBreakpointPlanner(unittest.TestCase):
    def _sample_segments(self):
        return [
            PromptSegment("sys", "system", 1200, volatility=0.0),
            PromptSegment("tools", "tools", 1600, volatility=0.02),
            PromptSegment("repo", "repo_map", 2200, volatility=0.08),
            PromptSegment("turn", "history", 1100, volatility=0.80),
        ]

    def test_optimal_plan_skips_volatile_tail(self):
        plan = plan_cache_breakpoints(self._sample_segments(), ProviderCacheProfile(), expected_turns=6)
        self.assertGreater(len(plan.breakpoint_indices), 0)
        self.assertNotIn("turn", plan.breakpoint_segment_ids)
        self.assertIn("repo", plan.breakpoint_segment_ids)
        self.assertGreater(plan.net_savings_tokens, 0.0)
        self.assertGreater(plan.estimated_hit_ratio, 0.5)

    def test_below_min_token_threshold_emits_no_breakpoints(self):
        small = [PromptSegment("sys", "system", 400, 0.0), PromptSegment("u", "user", 300, 0.1)]
        plan = plan_cache_breakpoints(small, ProviderCacheProfile(min_tokens_per_breakpoint=1024), expected_turns=5)
        self.assertEqual(plan.breakpoint_indices, ())
        self.assertEqual(plan.net_savings_tokens, 0.0)
        self.assertTrue(any("below provider minimum" in w for w in plan.warnings))

    def test_respects_max_breakpoints_and_min_increment(self):
        segs = [
            PromptSegment(f"s{i}", "context", 600, volatility=0.01 * i)
            for i in range(6)
        ]
        profile = ProviderCacheProfile(min_tokens_per_breakpoint=1024, min_increment_tokens=1000, max_breakpoints=2)
        plan = plan_cache_breakpoints(segs, profile, expected_turns=8)
        self.assertLessEqual(len(plan.blocks), 2)
        if plan.blocks:
            self.assertGreaterEqual(plan.blocks[0].cumulative_prefix_tokens, 1024)
            for b in plan.blocks[1:]:
                self.assertGreaterEqual(b.block_tokens, 1000)

    def test_single_turn_has_zero_hits_and_no_positive_savings(self):
        segs = self._sample_segments()
        plan = plan_cache_breakpoints(segs, ProviderCacheProfile(), expected_turns=1)
        self.assertEqual(plan.breakpoint_indices, ())
        self.assertEqual(estimate_kv_hit_ratio(segs, [0, 1], expected_turns=1), 0.0)

    def test_simulation_and_validation_errors(self):
        segs = self._sample_segments()
        sim = simulate_multi_turn_savings(segs, [0, 2], turns=5)
        self.assertGreater(sim.cached_read_tokens, 0)
        self.assertGreater(sim.savings_ratio, 0.2)

        with self.assertRaises(CachePlannerError):
            PromptSegment("bad", "system", -10, 0.0)
        with self.assertRaises(CachePlannerError):
            PromptSegment("bad2", "system", 100, 1.5)
        with self.assertRaises(CachePlannerError):
            plan_cache_breakpoints([], ProviderCacheProfile())
        with self.assertRaises(CachePlannerError):
            plan_cache_breakpoints([segs[0], segs[0]])

    def test_cli_demo_and_input_json(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["demo"])
        self.assertGreater(payload["plan"]["savings_ratio"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cache.json"
            p.write_text(
                json.dumps(
                    {
                        "expected_turns": 5,
                        "segments": [
                            {"segment_id": "sys", "kind": "system", "token_count": 1500, "volatility": 0.0},
                            {"segment_id": "tools", "kind": "tools", "token_count": 1500, "volatility": 0.05},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            res = json.loads(out.getvalue())
            self.assertEqual(res["total_tokens"], 3000)
            self.assertGreater(len(res["breakpoint_indices"]), 0)


if __name__ == "__main__":
    unittest.main()
