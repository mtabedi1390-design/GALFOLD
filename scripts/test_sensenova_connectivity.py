"""Perform exactly one minimal SenseNova request and print sanitized metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from galfold.providers import SenseNovaConfig, SenseNovaInternationalAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="sensenova-6.8-flash-lite")
    parser.add_argument("--base-url", default="https://token.sensenova.ai/v1")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    adapter = SenseNovaInternationalAdapter(SenseNovaConfig(
        model_id=args.model,
        base_url=args.base_url,
        timeout_seconds=args.timeout,
        max_output_tokens=256,
    ))
    result = adapter.chat([{"role": "user", "content": "Reply with exactly: GALFOLD_OK"}], max_output_tokens=256)
    print(json.dumps({
        "ok": result.ok,
        "http_status": result.status_code,
        "model_id": result.model_id,
        "latency_ms": result.latency_ms,
        "result": "success" if result.ok else result.error,
        "diagnostics": result.diagnostics,
    }))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
