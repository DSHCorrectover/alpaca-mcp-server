"""Tests for pre-trade risk governance (issue #60).

Covers the slicing case from the thread: five $48k orders against a
$200k daily cap — the fifth is vetoed because the cap applies to the
running total, not per-order.
"""

from __future__ import annotations

import importlib

import pytest
from alpaca_mcp_server import risk_governance
from alpaca_mcp_server.risk_governance import RiskGovernor


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.text = ""

    def json(self):
        return self._payload

    @property
    def is_error(self):
        return self.status_code >= 400


class FakeClient:
    def __init__(self, fills=None):
        self.fills = fills or []
        self.posted = []

    async def get(self, path, params=None):
        assert path == "/v2/account/activities/FILL"
        return FakeResponse(self.fills)

    async def post(self, path, json=None):
        self.posted.append(json)
        return FakeResponse({"id": "ok"})


@pytest.fixture
def fresh_governor(monkeypatch):
    monkeypatch.setenv("ALPACA_MAX_ORDER_NOTIONAL", "100000")
    monkeypatch.setenv("ALPACA_MAX_DAILY_TURNOVER", "200000")
    g = RiskGovernor()
    return g


def test_inert_without_env(monkeypatch):
    monkeypatch.delenv("ALPACA_MAX_ORDER_NOTIONAL", raising=False)
    monkeypatch.delenv("ALPACA_MAX_DAILY_TURNOVER", raising=False)
    g = RiskGovernor()
    assert g.enabled is False


@pytest.mark.asyncio
async def test_per_order_cap_veto(fresh_governor):
    body = {"symbol": "AAPL", "side": "buy", "notional": "150000", "type": "market"}
    veto = await fresh_governor.check(FakeClient(), body)
    assert veto is not None
    assert veto["error"]["reason_code"] == "MAX_ORDER_NOTIONAL"
    assert veto["error"]["vetoed"] is True


@pytest.mark.asyncio
async def test_slicing_fifth_order_vetoed(fresh_governor):
    """5 x $48k against $200k cap: veto lands on the order crossing the line."""
    client = FakeClient()
    vetoes = []
    for i in range(5):
        body = {"symbol": "AAPL", "side": "buy", "notional": "48000", "type": "market"}
        veto = await fresh_governor.check(client, body)
        if veto:
            vetoes.append((i + 1, veto["error"]["reason_code"]))
    assert vetoes == [(5, "MAX_DAILY_TURNOVER")]
    # and no order reached the wire
    assert client.posted == []


@pytest.mark.asyncio
async def test_turnover_seeded_from_fills(monkeypatch):
    """Pre-existing fills count toward the running total."""
    monkeypatch.setenv("ALPACA_MAX_ORDER_NOTIONAL", "200000")
    monkeypatch.setenv("ALPACA_MAX_DAILY_TURNOVER", "200000")
    g = RiskGovernor()
    client = FakeClient(fills=[
        {"price": "50", "qty": "1000"},   # $50k already traded today
    ])
    body = {"symbol": "AAPL", "side": "buy", "notional": "160000", "type": "market"}
    veto = await g.check(client, body)
    assert veto is not None
    assert veto["error"]["reason_code"] == "MAX_DAILY_TURNOVER"
    assert veto["error"]["running_total"] == 50000.0


@pytest.mark.asyncio
async def test_option_multiplier(fresh_governor):
    """Options valued with contract multiplier (default 100)."""
    body = {
        "symbol": "AAPL250321C00150000",
        "side": "buy",
        "qty": "10",
        "type": "limit",
        "limit_price": "5.00",
    }
    # 10 * 5.00 * 100 = 5000, under the 100k cap -> allowed
    veto = await fresh_governor.check(FakeClient(), body, is_option=True)
    assert veto is None
    # tighter cap proves the multiplier was applied
    tight = RiskGovernor()
    tight.max_order_notional = 4999.0
    veto2 = await tight.check(FakeClient(), body, is_option=True)
    assert veto2 is not None
    assert veto2["error"]["order_value"] == pytest.approx(5000.0)


@pytest.mark.asyncio
async def test_stop_limit_worst_price_conservative(fresh_governor):
    """stop_limit buy valued at the more expensive side."""
    body = {
        "symbol": "TSLA", "side": "buy", "qty": "100",
        "type": "stop_limit", "limit_price": "210", "stop_price": "205",
    }
    veto = await fresh_governor.check(FakeClient(), body)
    assert veto is None  # 100 * 210 = 21k, under caps
    g2 = RiskGovernor()
    g2.max_order_notional = 20000.0
    veto2 = await g2.check(FakeClient(), body)
    assert veto2 is not None  # 21k > 20k: valued at limit, not stop


@pytest.mark.asyncio
async def test_market_order_unknown_value_passes_with_note(fresh_governor):
    """Market orders without price reference: unknown -> skip cap, honest."""
    body = {"symbol": "AAPL", "side": "buy", "qty": "100", "type": "market"}
    veto = await fresh_governor.check(FakeClient(), body)
    assert veto is None  # unknown value: not vetoed on valuation


@pytest.mark.asyncio
async def test_activities_failure_degrades(monkeypatch):
    monkeypatch.setenv("ALPACA_MAX_DAILY_TURNOVER", "200000")
    g = RiskGovernor()

    class BrokenClient(FakeClient):
        async def get(self, path, params=None):
            return FakeResponse([], status=500)

    body = {"symbol": "AAPL", "side": "buy", "notional": "48000", "type": "market"}
    veto = await g.check(BrokenClient(), body)
    assert veto is None  # degraded: process-local total only
    body2 = {"symbol": "AAPL", "side": "buy", "notional": "180000", "type": "market"}
    veto2 = await g.check(BrokenClient(), body2)
    assert veto2 is not None  # 48k + 180k > 200k running total still enforced
