"""Unified application entry point for NIKKE PC Automation (EXE & Dev)."""

from __future__ import annotations

import argparse
import sys

from core.paths import ensure_user_data_seeded


def main() -> int:
    ensure_user_data_seeded()

    parser = argparse.ArgumentParser(description="NIKKE PC Automation")
    parser.add_argument(
        "--tool",
        choices=["dashboard", "roi_calibrator", "asset_cropper"],
        default="dashboard",
        help="GUI window to launch",
    )
    parser.add_argument("--cli", action="store_true", help="Run headless CLI scheduler")
    args, remaining = parser.parse_known_args()

    if args.cli:
        sys.argv = [sys.argv[0], *remaining]
        from main import main as cli_main

        return cli_main()

    if args.tool == "roi_calibrator":
        from tools.roi_calibrator import main as roi_main

        return roi_main()

    if args.tool == "asset_cropper":
        from tools.asset_cropper import main as crop_main

        return crop_main()

    from ui.qt_dashboard import main as dash_main

    return dash_main()


if __name__ == "__main__":
    raise SystemExit(main())
