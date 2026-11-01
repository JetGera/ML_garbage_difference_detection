from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import traceback
from pathlib import Path

try:
    from .runners import create_runner
except ImportError:
    from runners import create_runner


def _serialize_result(result) -> dict:
    return {
        "method_id": result.method_id,
        "method_name": result.method_name,
        "summary": result.summary,
        "metrics": result.metrics,
        "before_path": str(result.before_path),
        "after_path": str(result.after_path),
        "preview_text": result.preview_text,
        "preview_image_path": str(result.preview_image_path) if result.preview_image_path else None,
        "artifacts": {key: str(value) for key, value in result.artifacts.items()},
    }


READY_MARKER = "__READY__"
RESULT_MARKER = "__RESULT__"


def serve() -> None:
    """Persistent mode: keep models loaded and answer JSON-line requests.

    The launcher GUI often runs in a different conda env than the methods (it
    only needs tkinter), so analyses must happen in a subprocess. Spawning a
    fresh one per run meant reloading every model each time (~7 s for the
    "fast" precheck). In this mode one process stays alive, warms the shared
    models up front and caches a runner per method, so only the first analysis
    pays for loading.

    Protocol: one JSON request per stdin line; each response is a single line
    prefixed with RESULT_MARKER so library chatter on stdout cannot corrupt it.
    """
    import sys

    runners: dict[str, object] = {}
    try:
        try:
            from .shared_models import preload
        except ImportError:
            from shared_models import preload
        preload(device="auto")
    except Exception:  # a failed warm-up must not stop the worker
        pass

    print(READY_MARKER, flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue
        if request.get("cmd") == "quit":
            break
        try:
            method_id = request["method_id"]
            runner = runners.get(method_id)
            if runner is None:
                runner = create_runner(method_id, device=request.get("device", "auto"))
                runners[method_id] = runner
            result = runner.analyze(Path(request["before"]), Path(request["after"]))
            payload = {"ok": True, "result": _serialize_result(result)}
        except Exception as exc:
            payload = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
        # ensure_ascii keeps the wire format safe on consoles that are not UTF-8.
        sys.stdout.write(RESULT_MARKER + json.dumps(payload, ensure_ascii=True) + "\n")
        sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an analysis method inside its conda environment.")
    parser.add_argument("--serve", action="store_true",
                        help="Stay alive and answer JSON requests on stdin (keeps models warm).")
    parser.add_argument("--method-id")
    parser.add_argument("--before")
    parser.add_argument("--after")
    parser.add_argument("--output")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args()

    if args.serve:
        serve()
        return

    missing = [name for name in ("method_id", "before", "after", "output") if getattr(args, name) is None]
    if missing:
        parser.error("the following arguments are required: " + ", ".join(f"--{m.replace('_', '-')}" for m in missing))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        runner = create_runner(args.method_id, device=args.device, force_cpu=args.force_cpu)
        result = runner.analyze(Path(args.before), Path(args.after))
        payload = {"ok": True, "result": _serialize_result(result)}
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        payload = {
            "ok": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()