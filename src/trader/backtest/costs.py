"""Transaction cost model: slippage moves the fill price, commission is charged on notional."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Costs:
    commission_bps: float = 5.0
    slippage_bps: float = 5.0

    def buy_price(self, price: float) -> float:
        return price * (1 + self.slippage_bps / 1e4)

    def sell_price(self, price: float) -> float:
        return price * (1 - self.slippage_bps / 1e4)

    def commission(self, notional: float) -> float:
        return abs(notional) * self.commission_bps / 1e4
