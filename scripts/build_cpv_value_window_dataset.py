#!/usr/bin/env python3
"""Build buyer-day CPV values with custom window rules."""

from build_cpv_dataset import main


if __name__ == "__main__":
    main(configurable_rules=True, monetary=True)
