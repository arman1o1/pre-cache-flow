"""Backward-compatible script entry point delegating to ``prefix_optimizer.cli``."""

from __future__ import annotations

from prefix_optimizer.cli import main

if __name__ == "__main__":
    main()
