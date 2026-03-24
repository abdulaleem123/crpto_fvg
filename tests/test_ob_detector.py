"""
tests/test_ob_detector.py
──────────────────────────
Unit tests for the Order Block detector.
"""

import pytest
import pandas as pd
from datetime import datetime, timedelta

from analysis.order_block_detector import OrderBlockDetector


def make_candle(open_, high, low, close, volume=1000, ts=None):
    return {
        "timestamp": ts or datetime.utcnow(),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }


def make_df(candles: list) -> pd.DataFrame:
    df = pd.DataFrame(candles)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")
    return df


class TestOrderBlockDetector:

    def setup_method(self):
        self.detector = OrderBlockDetector(
            impulse_threshold_pct=1.5,
            lookback_candles=3,
        )

    def test_detects_bullish_ob(self):
        """A bearish candle followed by a strong bullish impulse should form a bullish OB."""
        now = datetime.utcnow()
        candles = []

        # Build 10 neutral candles
        for i in range(10):
            candles.append(make_candle(100, 102, 99, 101, ts=now + timedelta(hours=i)))

        # Bearish candle (potential OB) at index 10
        candles.append(make_candle(102, 103, 98, 99, ts=now + timedelta(hours=10)))

        # Strong bullish impulse at index 11 (3% body)
        candles.append(make_candle(99, 105, 99, 102, ts=now + timedelta(hours=11)))

        # More candles after (price stays above OB)
        for i in range(5):
            candles.append(make_candle(102, 104, 101, 103, ts=now + timedelta(hours=12 + i)))

        df = make_df(candles)
        current_price = 103.0

        obs = self.detector.detect("TESTUSDT", df, "4h", current_price, ob_type="bullish")

        assert len(obs) > 0
        ob = obs[0]
        assert ob.ob_type == "bullish"
        assert ob.low < current_price
        assert ob.is_active is True

    def test_no_ob_without_impulse(self):
        """Should not detect OB if no strong impulse follows."""
        now = datetime.utcnow()
        candles = []
        for i in range(15):
            # Alternating very small candles — no impulse
            close = 100 + (0.1 if i % 2 == 0 else -0.1)
            candles.append(make_candle(100, 100.2, 99.8, close, ts=now + timedelta(hours=i)))

        df = make_df(candles)
        obs = self.detector.detect("TESTUSDT", df, "4h", 100.0, ob_type="bullish")
        assert len(obs) == 0

    def test_bearish_ob_above_price(self):
        """Bearish OB should only be detected above current price."""
        now = datetime.utcnow()
        candles = []
        for i in range(10):
            candles.append(make_candle(100, 102, 99, 101, ts=now + timedelta(hours=i)))

        # Bullish candle (bearish OB candidate) at 110
        candles.append(make_candle(110, 115, 109, 114, ts=now + timedelta(hours=10)))

        # Strong bearish impulse
        candles.append(make_candle(114, 114, 107, 108, ts=now + timedelta(hours=11)))

        for i in range(3):
            candles.append(make_candle(108, 109, 106, 107, ts=now + timedelta(hours=12 + i)))

        df = make_df(candles)
        current_price = 100.0   # Below the bearish OB

        obs = self.detector.detect("TESTUSDT", df, "4h", current_price, ob_type="bearish")
        assert all(ob.ob_type == "bearish" for ob in obs)
        assert all(ob.low > current_price for ob in obs)

    def test_ob_marked_inactive_if_broken(self):
        """OB should be marked inactive if price later closes through it."""
        now = datetime.utcnow()
        candles = []

        for i in range(8):
            candles.append(make_candle(100, 102, 99, 101, ts=now + timedelta(hours=i)))

        # Bearish OB candle
        candles.append(make_candle(102, 103, 95, 96, ts=now + timedelta(hours=8)))

        # Bullish impulse
        candles.append(make_candle(96, 110, 96, 108, ts=now + timedelta(hours=9)))

        # Price rallies back up — OB still intact
        candles.append(make_candle(108, 112, 107, 111, ts=now + timedelta(hours=10)))

        # NOW price closes BELOW the OB low (95) — OB is broken
        candles.append(make_candle(100, 100, 90, 91, ts=now + timedelta(hours=11)))

        df = make_df(candles)
        obs = self.detector.detect("TESTUSDT", df, "4h", 91.0, ob_type="bullish")

        # Any OB from this zone should be inactive
        ob_in_zone = [ob for ob in obs if ob.low >= 90 and ob.high <= 110]
        assert all(not ob.is_active for ob in ob_in_zone)
