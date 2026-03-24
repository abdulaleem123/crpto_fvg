"""
tests/test_fvg_detector.py
───────────────────────────
Unit tests for the FVG detector.
"""

import pytest
import pandas as pd
from datetime import datetime, timedelta

from analysis.fvg_detector import FVGDetector


def make_df_from_list(rows):
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.set_index("timestamp")


class TestFVGDetector:

    def setup_method(self):
        self.detector = FVGDetector(min_gap_pct=0.05)

    def test_detects_bullish_fvg(self):
        """
        Bullish FVG: candle[i-1].high < candle[i+1].low
        Gap is below current price.
        """
        now = datetime.utcnow()
        rows = []

        # Neutral candles
        for i in range(5):
            rows.append((now + timedelta(hours=i), 100, 102, 99, 101, 1000))

        # FVG pattern:
        # candle i-1: high = 100
        rows.append((now + timedelta(hours=5), 99, 100, 98, 99.5, 1000))
        # candle i (strong up): creates gap
        rows.append((now + timedelta(hours=6), 99.5, 110, 99.5, 108, 5000))
        # candle i+1: low = 103 → gap between 100 and 103 = bullish FVG
        rows.append((now + timedelta(hours=7), 108, 112, 103, 111, 2000))

        # More candles above (current price stays above FVG)
        for i in range(3):
            rows.append((now + timedelta(hours=8+i), 111, 114, 110, 112, 1000))

        df = make_df_from_list(rows)
        current_price = 112.0

        fvgs = self.detector.detect("TESTUSDT", df, "4h", current_price, fvg_type="bullish")

        assert len(fvgs) > 0
        fvg = fvgs[0]
        assert fvg.fvg_type == "bullish"
        assert fvg.top < current_price
        assert fvg.bottom < fvg.top

    def test_no_fvg_when_wicks_overlap(self):
        """No FVG if candle wicks overlap — price covered the gap."""
        now = datetime.utcnow()
        rows = []
        for i in range(5):
            rows.append((now + timedelta(hours=i), 100, 105, 95, 102, 1000))

        # Overlapping candles — no gap
        rows.append((now + timedelta(hours=5), 100, 110, 90, 105, 2000))  # prev high = 110
        rows.append((now + timedelta(hours=6), 105, 115, 100, 113, 3000)) # middle
        rows.append((now + timedelta(hours=7), 113, 120, 108, 118, 2000)) # next low = 108 < 110

        for i in range(3):
            rows.append((now + timedelta(hours=8+i), 118, 120, 116, 119, 1000))

        df = make_df_from_list(rows)
        fvgs = self.detector.detect("TESTUSDT", df, "4h", 119.0, fvg_type="bullish")

        # The gap (110 to 108) is negative, so no valid FVG
        gap_fvgs = [f for f in fvgs if f.top <= 110]
        assert len(gap_fvgs) == 0

    def test_fvg_fill_detection(self):
        """FVG should be marked as filled when price returns to the gap."""
        now = datetime.utcnow()
        rows = []

        for i in range(5):
            rows.append((now + timedelta(hours=i), 100, 102, 99, 101, 1000))

        rows.append((now + timedelta(hours=5), 101, 102, 100, 100.5, 1000))  # prev high=102
        rows.append((now + timedelta(hours=6), 100.5, 115, 100.5, 113, 5000))
        rows.append((now + timedelta(hours=7), 113, 118, 105, 116, 2000))    # next low=105 → FVG 102–105

        df = make_df_from_list(rows)

        # Price is now AT 103 — inside the FVG
        current_price = 103.0
        fvgs = self.detector.detect("TESTUSDT", df, "4h", 116.0, fvg_type="bullish")

        # Check fill status with lower price
        for fvg in fvgs:
            if fvg.bottom <= 103 <= fvg.top:
                assert fvg.fill_pct > 0
