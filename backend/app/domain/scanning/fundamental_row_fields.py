"""Fundamental fields a scan row carries in its details JSON only.

The scan-result assembler writes them; both persistence adapters read them
back from details and filter on them through JSON bindings, so adding one here
needs no table column.
"""

from __future__ import annotations

# Valuation, return and balance-sheet ratios, in stock_fundamentals units:
# percentages in percentage points, debt/equity and the multiples as ratios.
PROMOTED_RATIO_FIELDS: tuple[str, ...] = (
    "roe",
    "roa",
    "gross_margin",
    "operating_margin",
    "profit_margin",
    "debt_to_equity",
    "pe_ratio",
    "price_to_book",
    "price_to_fcf",
)

# True when the growth value's base period makes the percentage meaningful
# (growth_cadence_service quality ``ok``); absent without a value or quality.
GROWTH_RELIABILITY_FIELDS: tuple[str, ...] = (
    "eps_growth_qq_reliable",
    "sales_growth_qq_reliable",
    "eps_growth_yy_reliable",
    "sales_growth_yy_reliable",
)

# Per-row dicts: the provider of each promoted value, and the quality code of
# each growth value.
FUNDAMENTAL_ROW_DICT_FIELDS: tuple[str, ...] = ("fundamental_sources", "growth_quality")

FUNDAMENTAL_ROW_FIELDS: tuple[str, ...] = (
    PROMOTED_RATIO_FIELDS + GROWTH_RELIABILITY_FIELDS + FUNDAMENTAL_ROW_DICT_FIELDS
)
