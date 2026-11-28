#!/usr/bin/env python3
"""Build buyer-day windows of reported CPV tender values."""

from build_cpv_dataset import main


if __name__ == "__main__":
    main(monetary=True)
