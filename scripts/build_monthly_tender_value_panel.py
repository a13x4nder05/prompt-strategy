#!/usr/bin/env python3
"""Build the TED first-call panel with historical reported award-value features."""

from build_monthly_tender_panel import main


if __name__ == "__main__":
    main(award_values=True)
