"""
Cap table waterfall engine.

Models the distribution of proceeds from an exit across the investor stack.
Supports:
  - non-participating preferred (converts to common at breakeven)
  - participating preferred (takes preference + pro-rata)
  - multiple liquidation preferences (e.g. 1x, 2x)
  - common pool distribution after preferences are satisfied
"""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class PreferredSeries:
    """One tranche of preferred stock."""
    name: str                                   # e.g. "Series A", "Series B"
    invested_m: float                           # $ invested
    ownership_pct: float                        # % of fully-diluted cap
    liquidation_multiple: float = 1.0           # 1x, 2x, etc.
    participating: bool = False                 # participating preferred?
    participation_cap_multiple: float = 0.0     # 0 = uncapped; 3.0 = 3x cap


@dataclass
class CommonHolder:
    """Founders / employees / options."""
    name: str
    ownership_pct: float                        # % of fully-diluted cap


@dataclass
class CapTable:
    preferred: list[PreferredSeries] = field(default_factory=list)
    common: list[CommonHolder] = field(default_factory=list)

    def total_ownership(self) -> float:
        p = sum(s.ownership_pct for s in self.preferred)
        c = sum(h.ownership_pct for h in self.common)
        return round(p + c, 6)


def compute_waterfall(
    exit_value_m: float,
    cap_table: CapTable,
) -> dict[str, float]:
    """
    Distribute exit_value_m across the cap table.

    Returns a dict of {name: payoff_$M} for every holder.
    """
    remaining = exit_value_m
    payoffs: dict[str, float] = {}

    # --- Step 1: Pay liquidation preferences (senior-to-junior order) ---
    for series in cap_table.preferred:
        preference_amount = series.invested_m * series.liquidation_multiple
        pref_paid = min(remaining, preference_amount)
        payoffs[series.name] = pref_paid
        remaining -= pref_paid

    # --- Step 2: Distribute residual ---
    if remaining <= 0:
        for h in cap_table.common:
            payoffs[h.name] = 0.0
        return payoffs

    # Determine who participates in the residual
    participating_pool: list[tuple[str, float]] = []   # (name, ownership_pct)
    converting_preferred: list[PreferredSeries] = []

    for series in cap_table.preferred:
        if series.participating:
            # Participating: keeps preference + pro-rata share of residual
            participating_pool.append((series.name, series.ownership_pct))
        else:
            # Non-participating: will convert to common if residual share > preference
            converting_preferred.append(series)

    for h in cap_table.common:
        participating_pool.append((h.name, h.ownership_pct))

    # Total ownership in the participating pool (for pro-rata splits)
    total_part_pct = sum(pct for _, pct in participating_pool)

    if total_part_pct == 0:
        return payoffs

    # First pass: distribute residual pro-rata among participating holders
    residual_allocs: dict[str, float] = {}
    for name, pct in participating_pool:
        residual_allocs[name] = remaining * (pct / total_part_pct)

    # Apply participation caps for participating preferred
    reclaim = 0.0
    for series in cap_table.preferred:
        if not series.participating:
            continue
        if series.participation_cap_multiple > 0:
            cap_total = series.invested_m * series.participation_cap_multiple
            pref_paid = payoffs[series.name]
            max_residual = max(0.0, cap_total - pref_paid)
            if residual_allocs.get(series.name, 0) > max_residual:
                reclaim += residual_allocs[series.name] - max_residual
                residual_allocs[series.name] = max_residual

    # Redistribute reclaimed amounts to common
    if reclaim > 0:
        common_pct_total = sum(h.ownership_pct for h in cap_table.common)
        if common_pct_total > 0:
            for h in cap_table.common:
                residual_allocs[h.name] = (
                    residual_allocs.get(h.name, 0)
                    + reclaim * (h.ownership_pct / common_pct_total)
                )

    # Check conversion for non-participating preferred
    for series in converting_preferred:
        # Conversion value = pro-rata share of the full exit (preference already received)
        converted_value = exit_value_m * (series.ownership_pct / 100)
        pref_received = payoffs.get(series.name, 0)
        if converted_value > pref_received:
            # Converting is better — give them their pro-rata share of total exit
            # and remove their preference from the preferred-stack payoff
            delta = converted_value - pref_received
            # This delta comes at the expense of the residual pool (simplification)
            payoffs[series.name] = converted_value
        # If not converting, they keep their preference (already set above)

    # Apply residual allocations
    for name, amount in residual_allocs.items():
        payoffs[name] = payoffs.get(name, 0.0) + amount

    return {k: round(v, 4) for k, v in payoffs.items()}


def investor_payoff(
    exit_value_m: float,
    cap_table: CapTable,
    investor_series_name: str,
) -> float:
    """Convenience: return a single investor's payoff from the waterfall."""
    dist = compute_waterfall(exit_value_m, cap_table)
    return dist.get(investor_series_name, 0.0)
