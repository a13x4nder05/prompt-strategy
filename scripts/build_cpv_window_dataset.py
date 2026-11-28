#!/usr/bin/env python3
"""Build a daily CPV panel with configurable window rules."""

from build_cpv_dataset import main


if __name__ == "__main__":
    main(configurable_rules=True)
