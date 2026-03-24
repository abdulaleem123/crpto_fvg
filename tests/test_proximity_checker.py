"""
tests/test_proximity_checker.py
─────────────────────────────────
Unit tests for proximity checker and scoring engine.
"""

import pytest
from datetime import datetime

from analysis.proximity_checker import ProximityChecker
from analysis.scoring_engine import ScoringEngine
from models.token import Token
from models.order_block import OrderBlock
from models.fvg import FairValueGap


def make_token(symbol="TESTUSDT", price=100.0):
    return Token(
        symbol=symbol,
        base="TEST",
        quote="USDT",
        exchange="binance",
        current_price=price,
        volume_24h_usdt=5_000_000,
    )


def make_ob(low, high, tf="4h", active=True):
    return OrderBlock(
        symbol="TESTUSDT",
        timeframe=tf,
        timestamp=datetime.utcnow(),
        high=high,
        low=low,
        open=low + 0.5,
        close=low + 0.2,
        ob_type="bullish",
        is_active=active,
    )


def make_fvg(bottom, top, tf="4h", filled=False):
    return FairValueGap(
        symbol="TESTUSDT",
        timeframe=tf,
        timestamp=datetime.utcnow(),
        top=top,
        bottom=bottom,
        fvg_type="bullish",
        is_filled=filled,
        gap_size_pct=((top - bottom) / bottom) * 100,
    )


class TestProximityChecker:

    def setup_method(self):
        self.checker = ProximityChecker(threshold_pct=2.0)

    def test_token_near_ob(self):
        """Token within 2% of OB should be flagged near_ob_zone."""
        token = make_token(price=102.0)
        token.order_blocks = [make_ob(low=100.0, high=101.0)]  # 1% away

        result = self.checker.check_token(token)
        assert result.near_ob_zone is True
        assert result.nearest_ob is not None

    def test_token_not_near_ob(self):
        """Token far from OB should NOT be flagged."""
        token = make_token(price=120.0)
        token.order_blocks = [make_ob(low=100.0, high=101.0)]  # ~18% away

        result = self.checker.check_token(token)
        assert result.near_ob_zone is False

    def test_token_inside_ob(self):
        """Token inside OB zone should be flagged near and inside."""
        token = make_token(price=100.5)
        token.order_blocks = [make_ob(low=100.0, high=101.0)]

        result = self.checker.check_token(token)
        assert result.near_ob_zone is True
        assert self.checker.is_inside_any_zone(token) is True

    def test_token_near_fvg(self):
        """Token within 2% of FVG bottom should be flagged near_fvg_zone."""
        token = make_token(price=103.0)
        token.fvgs = [make_fvg(bottom=100.0, top=102.0)]  # 1% away

        result = self.checker.check_token(token)
        assert result.near_fvg_zone is True

    def test_filled_fvg_not_counted(self):
        """Filled FVGs should not trigger near_fvg_zone."""
        token = make_token(price=103.0)
        token.fvgs = [make_fvg(bottom=100.0, top=102.0, filled=True)]

        result = self.checker.check_token(token)
        assert result.near_fvg_zone is False


class TestScoringEngine:

    def setup_method(self):
        self.engine = ScoringEngine()

    def test_score_increases_with_proximity(self):
        """Token closer to zone should score higher."""
        token_near = make_token(price=101.5)  # 0.5% from OB
        token_near.order_blocks = [make_ob(low=100.0, high=101.0)]

        token_far = make_token(price=110.0)   # 10% from OB
        token_far.order_blocks = [make_ob(low=100.0, high=101.0)]

        scored_near = self.engine.score_token(token_near)
        scored_far = self.engine.score_token(token_far)

        assert scored_near.proximity_score > scored_far.proximity_score

    def test_higher_tf_increases_score(self):
        """Monthly OB should score higher than 4H OB at same distance."""
        token_4h = make_token(price=102.0)
        token_4h.order_blocks = [make_ob(low=100.0, high=101.0, tf="4h")]

        token_monthly = make_token(price=102.0)
        token_monthly.order_blocks = [make_ob(low=100.0, high=101.0, tf="1M")]

        scored_4h = self.engine.score_token(token_4h)
        scored_monthly = self.engine.score_token(token_monthly)

        assert scored_monthly.proximity_score > scored_4h.proximity_score

    def test_confluence_bonus(self):
        """Token with both OB and FVG near should score higher than either alone."""
        token_ob_only = make_token(price=102.0)
        token_ob_only.order_blocks = [make_ob(low=100.0, high=101.0)]

        token_both = make_token(price=102.0)
        token_both.order_blocks = [make_ob(low=100.0, high=101.0)]
        token_both.fvgs = [make_fvg(bottom=100.5, top=101.5)]

        scored_ob_only = self.engine.score_token(token_ob_only)
        scored_both = self.engine.score_token(token_both)

        assert scored_both.proximity_score > scored_ob_only.proximity_score

    def test_score_capped_at_100(self):
        """Score should never exceed 100."""
        token = make_token(price=100.5)
        token.order_blocks = [
            make_ob(low=100.0, high=101.0, tf="1M"),
            make_ob(low=100.2, high=100.8, tf="1w"),
        ]
        token.fvgs = [
            make_fvg(bottom=100.0, top=100.4, tf="1M"),
            make_fvg(bottom=100.1, top=100.5, tf="1w"),
        ]

        scored = self.engine.score_token(token)
        assert scored.proximity_score <= 100.0

    def test_score_all_returns_sorted(self):
        """score_all() should return tokens sorted descending by score."""
        tokens = []
        for price in [110.0, 101.5, 105.0, 102.0]:
            t = make_token(price=price)
            t.order_blocks = [make_ob(low=100.0, high=101.0)]
            tokens.append(t)

        scored = self.engine.score_all(tokens)
        scores = [t.proximity_score for t in scored]
        assert scores == sorted(scores, reverse=True)
