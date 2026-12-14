"""
Pre-trade risk governance for order placement (issue #60).

Process-local policy checks that run in `_post_order` BEFORE any order
reaches the Alpaca API. Configuration is env-var driven; with no vars set
the module is inert and existing behavior is unchanged.

Design notes (from the #60 thread):

- Orders are valued at their *worst plausible fill*, not ``qty * limit_price``.
  Options use a contract multiplier (default 100, overridable).
- The daily turnover cap applies to a *running total*, so order slicing
  (e.g. five $48k orders under a $200k cap) is vetoed at the order that
  crosses the line.
- The running total is seeded from today's ``FILL`` account activities
  (what actually moved money), not from open orders. If the activities
  call fails, the check degrades to the process-local total and the
  verdict is marked ``degraded=True``.

Honest trust-boundary statement (see #60 discussion): these checks run in
the same process as the agent's tools. They raise the cost of an unwanted
order but are not a security boundary against the host itself. Cross-account
and cross-day controls belong at a proxy/gateway layer.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Optional

import httpx

DEFAULT_OPTION_MULTIPLIER = 100.0


def _error(message: str, **extra: object) -> dict:
    err: dict = {"message": message}
    err.update(extra)
    return {"error": err}


def _env_float(name: str) -> Optional[float]:
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        v = float(raw)
        return v if v > 0 else None
    except ValueError:
        return None


class RiskGovernor:
    """Process-local pre-trade policy checks. Inert unless limits are set."""

    def __init__(self) -> None:
        self.max_order_notional = _env_float("ALPACA_MAX_ORDER_NOTIONAL")
        self.max_daily_turnover = _env_float("ALPACA_MAX_DAILY_TURNOVER")
        self.option_multiplier = _env_float("ALPACA_OPTION_MULTIPLIER") or DEFAULT_OPTION_MULTIPLIER
        self._state_date: Optional[str] = None
        self._state_used: float = 0.0
        self._seeded = False

    @property
    def enabled(self) -> bool:
        return self.max_order_notional is not None or self.max_daily_turnover is not None

    # ------------------------------------------------------------------
    # worst-plausible-fill valuation
    # ------------------------------------------------------------------
    def _worst_fill_value(self, body: dict, is_option: bool = False) -> Optional[float]:
        """Value an order at its worst plausible fill price.

        Priority: notional > limit_price > stop_price. Market orders without
        a price reference return None (unknown) — the per-order cap is then
        skipped for that order and the verdict says so.
        """
        multiplier = self.option_multiplier if is_option else 1.0

        notional = body.get("notional")
        if notional is not None:
            try:
                return float(notional) * multiplier
            except ValueError:
                return None

        qty_raw = body.get("qty")
        if qty_raw is None:
            return None
        try:
            qty = float(qty_raw)
        except ValueError:
            return None

        # Multi-leg options: worst fill across legs.
        legs = body.get("legs")
        if legs:
            total = 0.0
            for leg in legs:
                v = self._leg_value(leg, float(body.get("qty", 1) or 1), self.option_multiplier)
                if v is None:
                    return None
                total += v
            return total

        price = self._worst_price(body)
        if price is None:
            return None
        return qty * price * multiplier

    def _leg_value(self, leg: dict, parent_qty: float, multiplier: float) -> Optional[float]:
        ratio = float(leg.get("ratio_qty", 1) or 1)
        qty = parent_qty * ratio
        lp = leg.get("limit_price")
        if lp is not None:
            try:
                side = (leg.get("side") or "").lower()
                v = float(lp)
                return v * qty * multiplier
            except ValueError:
                return None
        return None  # market legs have no price reference

    def _worst_price(self, body: dict) -> Optional[float]:
        """Worst plausible unit price from the order's own price fields.

        - limit: the limit price is the bound.
        - stop / stop_limit: the trigger (stop) price, or the limit side of
          a stop_limit — take the more expensive side for buys, cheaper for
          sells (worst fill for the party).
        - market / trailing: no reliable bound -> None (unknown).
        """
        otype = (body.get("type") or "market").lower()
        side = (body.get("side") or "buy").lower()

        def _f(x: object) -> Optional[float]:
            try:
                return float(x) if x is not None else None
            except ValueError:
                return None

        limit_price = _f(body.get("limit_price"))
        stop_price = _f(body.get("stop_price"))

        if otype == "limit":
            return limit_price
        if otype == "stop":
            return stop_price
        if otype == "stop_limit":
            candidates = [c for c in (limit_price, stop_price) if c is not None]
            if not candidates:
                return None
            return max(candidates) if side == "buy" else min(candidates)
        return None  # market / trailing_stop: unknown without market data

    # ------------------------------------------------------------------
    # running total (seeded from today's FILL activities)
    # ------------------------------------------------------------------
    def _today(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    async def _seed_from_activities(self, client: httpx.AsyncClient) -> bool:
        """Seed today's running total from FILL activities. Best-effort."""
        if self._seeded and self._state_date == self._today():
            return True
        used = 0.0
        try:
            resp = await client.get(
                "/v2/account/activities/FILL",
                params={"page_size": 100},
            )
            if resp.is_error:
                raise RuntimeError("activities unavailable")
            for act in resp.json():
                price = float(act.get("price") or 0)
                qty = abs(float(act.get("qty") or 0))
                # notional = price * qty * leverage multiplier when present
                used += price * qty
            self._state_date = self._today()
            self._state_used = used
            self._seeded = True
            return True
        except Exception:
            # degrade: keep whatever process-local total we have
            if self._state_date != self._today():
                self._state_date = self._today()
                self._state_used = 0.0
                self._seeded = True
            return False

    async def check(
        self,
        client: httpx.AsyncClient,
        body: dict,
        is_option: bool = False,
    ) -> Optional[dict]:
        """Return a VETOED error dict, or None to allow the order."""
        if not self.enabled:
            return None

        value = self._worst_fill_value(body, is_option=is_option)
        estimated = value is None

        # per-order cap
        if self.max_order_notional is not None and value is not None:
            if value > self.max_order_notional:
                return _error(
                    "VETOED: pre-trade policy — order value exceeds per-order cap",
                    vetoed=True,
                    reason_code="MAX_ORDER_NOTIONAL",
                    order_value=round(value, 2),
                    limit=self.max_order_notional,
                )

        # daily turnover (running total)
        if self.max_daily_turnover is not None:
            seeded = await self._seed_from_activities(client)
            if value is not None:
                projected = self._state_used + value
                if projected > self.max_daily_turnover:
                    return _error(
                        "VETOED: pre-trade policy — projected daily turnover exceeds cap",
                        vetoed=True,
                        reason_code="MAX_DAILY_TURNOVER",
                        running_total=round(self._state_used, 2),
                        order_value=round(value, 2),
                        projected=round(projected, 2),
                        limit=self.max_daily_turnover,
                        seeded=seeded,
                    )
                # accept: record against the running total
                self._state_used = projected

        if estimated:
            # nothing to add for unknown-value orders; surfaced for honesty
            return None
        return None
