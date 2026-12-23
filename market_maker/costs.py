"""What a broker charges for a fill, so backtests can be judged after costs.

A market maker earns fractions of a cent a share, so costs decide whether a
setting is worth trading. Interactive Brokers' tiered plan charges per share
with a minimum per *order*, which makes small orders far more expensive than
the per-share rate suggests: $0.35 on 10 shares is 3.5 cents a share.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CommissionPlan:
    per_share: float = 0.0
    min_per_order: float = 0.0
    max_pct_of_value: float = 0.0  # 0 = no cap
    passes_exchange_fees: bool = False


# Lowest volume tier, as published in December 2026.
PLANS = {
    "none": CommissionPlan(),
    "ibkr_tiered": CommissionPlan(0.0035, 0.35, 0.01, passes_exchange_fees=True),
    "ibkr_fixed": CommissionPlan(0.005, 1.00, 0.01),
}


class CostModel:
    """Turns fills into dollars charged. Built from the config's ``costs`` section."""

    def __init__(self, costs: dict = None, fee_per_share: float = 0.0):
        costs = costs or {}
        name = costs.get("commission_plan") or "none"
        if name not in PLANS:
            raise ValueError(f"unknown commission_plan {name!r}; choose from {', '.join(PLANS)}")
        self.plan = PLANS[name]
        self.maker_rebate = float(costs.get("maker_rebate") or 0)
        self.taker_fee = float(costs.get("taker_fee") or 0)
        self.fee_per_share = fee_per_share

    def _commission(self, qty: int, notional: float) -> float:
        """Commission on everything an order has filled so far."""
        if qty <= 0:
            return 0.0
        commission = max(qty * self.plan.per_share, self.plan.min_per_order)
        if self.plan.max_pct_of_value:
            commission = min(commission, notional * self.plan.max_pct_of_value)
        return commission

    def charge(self, prior_qty: int, prior_notional: float, qty: int, price: float, passive: bool) -> float:
        """Cost of filling `qty` more shares of an order that already filled `prior_qty`.

        The order minimum is charged once, on the first fill, and later fills
        use it up. Negative means the exchange rebate exceeded the commission.
        """
        cost = (self._commission(prior_qty + qty, prior_notional + qty * price)
                - self._commission(prior_qty, prior_notional))
        if self.plan.passes_exchange_fees:
            cost += qty * (-self.maker_rebate if passive else self.taker_fee)
        return cost + qty * self.fee_per_share
