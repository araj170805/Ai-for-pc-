"""SkyPilot AI command-line entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence

from app.core.config import AppSettings, ConfigurationError, load_settings
from app.core.orchestrator import Orchestrator
from app.monitoring.logger import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for SkyPilot AI."""
    parser = argparse.ArgumentParser(
        prog="skypilot-ai",
        description="SkyPilot AI — Real-time Multimodal Computer-Use AI Agent (Foundation).",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to the .env configuration file (default: .env).",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate configuration, print redacted summary, and exit.",
    )
    parser.add_argument(
        "--json-logs",
        action="store_true",
        help="Emit structured JSON log lines to stdout/stderr.",
    )
    return parser


async def _run_foundation(settings: AppSettings, *, json_logs: bool) -> int:
    logger = configure_logging(
        level=settings.log_level.value,
        json_format=json_logs,
        secrets=settings.secret_values(),
    )
    orchestrator = Orchestrator(settings=settings, logger=logger)
    await orchestrator.start_dry_run()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Load configuration, validate safety boundaries, and initialize SkyPilot AI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        settings = load_settings(env_file=args.env_file)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.check_config:
        print(json.dumps(settings.safe_summary(), indent=2))
        return 0

    return asyncio.run(_run_foundation(settings, json_logs=args.json_logs))


if __name__ == "__main__":
    raise SystemExit(main())
