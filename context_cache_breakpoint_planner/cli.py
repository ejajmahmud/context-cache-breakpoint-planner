"""CLI entrypoint for context-cache-breakpoint-planner."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import CachePlannerError, plan_from_payload


def _demo_payload() -> Dict[str, Any]:
    return {
        "expected_turns": 6,
        "profile": {
            "provider_name": "anthropic-style-kv",
            "min_tokens_per_breakpoint": 1024,
            "min_increment_tokens": 512,
            "max_breakpoints": 4,
            "cache_read_multiplier": 0.10,
            "cache_write_multiplier": 1.25,
        },
        "segments": [
            {"segment_id": "system_prompt", "kind": "system", "token_count": 1200, "volatility": 0.0},
            {"segment_id": "tool_schemas", "kind": "tools", "token_count": 1850, "volatility": 0.02},
            {"segment_id": "repo_map", "kind": "repo_map", "token_count": 2600, "volatility": 0.08},
            {"segment_id": "episodic_mem", "kind": "memory", "token_count": 900, "volatility": 0.15},
            {"segment_id": "chat_history", "kind": "history", "token_count": 1400, "volatility": 0.70},
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="context-cache-breakpoint-planner",
        description="Plan optimal LLM prompt KV-cache breakpoints across multi-turn segments.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in multi-turn prompt caching demo")
    parser.add_argument("--input", type=str, help="Path to JSON payload containing segments and profile")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        plan = plan_from_payload(_demo_payload())
        if args.json:
            print(json.dumps({"demo": True, "plan": plan.to_dict()}, indent=2))
        else:
            print(
                f"provider={plan.provider_name} breakpoints={list(plan.breakpoint_segment_ids)} "
                f"hit_ratio={plan.estimated_hit_ratio:.3f} savings={plan.savings_ratio:.1%}"
            )
        return 0

    if not args.input:
        parser.error("Provide --input <path> or --demo")

    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        plan = plan_from_payload(payload)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, CachePlannerError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        print(
            f"provider={plan.provider_name} total_tokens={plan.total_tokens} "
            f"breakpoints={list(plan.breakpoint_segment_ids)} "
            f"hit_ratio={plan.estimated_hit_ratio:.3f} savings={plan.savings_ratio:.1%}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
