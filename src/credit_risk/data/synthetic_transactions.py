"""Synthetic bank statements with known transaction categories.

Each statement covers one month of one synthetic borrower: salary and other
credits, housing, utilities, groceries, transport, insurance, debt payments,
discretionary spending and transfers between own accounts. Amounts scale with
the income of the borrower. A description is a payment type, a merchant and a
reference number, as banks print them.

Two features decide how hard a description is to classify. A share
``opaque_rate`` of the descriptions does not show the category, such as rent
paid to a person. With ``new_merchants`` the merchants differ from those of
the default list, which measures how a classifier trained on one list
transfers to another. All merchants and persons are invented, and the texts
are not a sample of real statements.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from credit_risk.data.synthetic import SyntheticSpec, make_synthetic

INCOME = ("salary", "other_income")
COMMITTED = (
    "housing",
    "utilities",
    "groceries",
    "transport",
    "insurance",
    "debt_payment",
)
CATEGORIES = (*INCOME, *COMMITTED, "discretionary", "own_transfer")
_STREAM = 363

KNOWN: dict[str, tuple[str, ...]] = {
    "salary": (
        "NORTHFIELD LOGISTICS PAYROLL",
        "HARBOR CLINIC PAYROLL",
        "CITY SCHOOLS SALARY",
        "ELM FOUNDRY PAYROLL",
    ),
    "other_income": (
        "STATE BENEFIT PMT",
        "CHILD SUPPORT CR",
        "PENSION FUND EAST",
        "TAX REFUND",
    ),
    "housing": (
        "RIVERSIDE APARTMENTS RENT",
        "HOMESTEAD MORTGAGE",
        "PARKVIEW PROPERTY MGMT RENT",
    ),
    "utilities": (
        "TRI COUNTY ELECTRIC",
        "METRO WATER DEPT",
        "BLUEWAVE INTERNET",
        "VALLEY GAS CO",
    ),
    "groceries": (
        "GREENLEAF MARKET",
        "HARVEST FOODS",
        "CORNER GROCERY",
        "SUNNY SUPERMARKET",
    ),
    "transport": (
        "CITY TRANSIT PASS",
        "FASTLANE FUEL",
        "ROUTE 9 GAS STATION",
        "DOWNTOWN PARKING",
    ),
    "insurance": ("SHIELD AUTO INSURANCE", "EVERSAFE LIFE INS", "HOMEGUARD INSURANCE"),
    "debt_payment": (
        "SUMMIT CARD PAYMENT",
        "CAMPUS STUDENT LOAN",
        "DRIVEWAY AUTO LOAN",
        "LAKESIDE CREDIT CARD PMT",
    ),
    "discretionary": (
        "BLUE DOOR CAFE",
        "STARLIGHT CINEMA",
        "NORTHSIDE GYM",
        "PAPER MOON BOOKS",
        "TAVERN ON SIXTH",
        "STREAMBOX SUBSCRIPTION",
    ),
    "own_transfer": ("TRANSFER SAVINGS", "ONLINE TRANSFER CHECKING"),
}
NEW: dict[str, tuple[str, ...]] = {
    "salary": ("ASPEN FREIGHT PAYROLL", "ST MARY HOSPITAL SALARY", "BRIGHTSIDE WAGES"),
    "other_income": ("COUNTY ASSISTANCE PMT", "ALIMONY CR", "RETIREMENT FUND"),
    "housing": ("CEDAR COURT LEASING", "FIRST HOME LENDING", "MAPLE LOFTS RENT"),
    "utilities": ("RURAL POWER COOP", "TOWN SEWER AND TRASH", "FIBERLINK BROADBAND"),
    "groceries": ("OLD MILL PROVISIONS", "SUNRISE PANTRY", "FRESH BASKET FOODS"),
    "transport": ("PETROL POINT", "RAIL COMMUTER TICKET", "QUICKRIDE TAXI"),
    "insurance": ("ALLIED MUTUAL POLICY", "TRUSTWELL ASSURANCE", "PREMIER AUTO INS"),
    "debt_payment": (
        "BEACON PERSONAL LOAN",
        "PIONEER FINANCE INSTALLMENT",
        "ORCHARD CARD PMT",
    ),
    "discretionary": (
        "THE COPPER KETTLE",
        "PIXEL ARCADE",
        "VELVET SALON",
        "GARDEN AND GIFT",
        "SIDELINE SPORTS",
    ),
    "own_transfer": ("MOVE TO MY SAVINGS", "INTERNAL TRANSFER"),
}
PERSONS = ("R NOVAK", "M HADDAD", "J LEE", "P SHARMA", "L SILVA")
# Payment types do not tell the category.
DEBIT_TYPES = ("POS", "DEBIT CARD", "ACH DEBIT", "WEB PMT")
CREDIT_TYPES = ("ACH CREDIT", "DIRECT DEP", "DEPOSIT")


@dataclass(frozen=True)
class Statements:
    """Transactions with their true categories.

    ``table`` has one row per transaction with ``applicant``, ``amount``
    (negative for debits), ``description``, ``category`` and ``opaque``.
    """

    table: pd.DataFrame


def _describe(
    rng: np.random.Generator,
    category: str,
    credit: bool,
    opaque: bool,
    merchants: dict[str, tuple[str, ...]],
) -> str:
    number = int(rng.integers(1000, 99999))
    if opaque and category in ("housing", "other_income", "own_transfer"):
        return f"P2P {'FROM' if credit else 'TO'} {rng.choice(PERSONS)} {number}"
    if opaque:
        return f"{rng.choice(CREDIT_TYPES if credit else DEBIT_TYPES)} REF {number}"
    kind = rng.choice(CREDIT_TYPES if credit else DEBIT_TYPES)
    return f"{kind} {number} {rng.choice(merchants[category])}"


def _month(
    rng: np.random.Generator, income: float, debt: float
) -> list[tuple[str, float]]:
    """Category and signed amount of the transactions of one month."""

    def split(category: str, total: float, n: int) -> list[tuple[str, float]]:
        shares = rng.dirichlet(np.full(n, 4.0))
        return [(category, -max(round(total * s, 2), 1.0)) for s in shares]

    other = 0.15 * income * rng.uniform(0.5, 1.5) if rng.uniform() < 0.3 else 0.0
    rows = [("salary", round((income - other) / 2, 2))] * 2
    if other:
        rows.append(("other_income", round(other, 2)))
    rows += split("housing", income * rng.uniform(0.2, 0.4), 1)
    rows += split("utilities", income * rng.uniform(0.03, 0.07), 3)
    rows += split("groceries", income * rng.uniform(0.06, 0.14), 2 + rng.poisson(4))
    rows += split("transport", income * rng.uniform(0.03, 0.09), 1 + rng.poisson(3))
    rows += split(
        "insurance", income * rng.uniform(0.02, 0.06), 1 + int(rng.integers(2))
    )
    if debt > 0:
        rows += split("debt_payment", debt, 1 + int(rng.integers(2)))
    rows += split("discretionary", income * rng.uniform(0.05, 0.2), 4 + rng.poisson(6))
    if rng.uniform() < 0.5:
        rows += split("own_transfer", income * rng.uniform(0.05, 0.2), 1)
    if rng.uniform() < 0.4:
        rows.append(("own_transfer", round(income * rng.uniform(0.05, 0.3), 2)))
    return rows


def make_statements(
    n: int = 200,
    opaque_rate: float = 0.1,
    new_merchants: bool = False,
    seed: int = 0,
) -> Statements:
    """One month of transactions for each of ``n`` synthetic borrowers.

    Debt payments follow the debt ratio of the borrower, capped at 40% of
    income.
    """
    if not 0 <= opaque_rate <= 1:
        raise ValueError("opaque_rate must be in [0, 1]")
    borrowers = make_synthetic(SyntheticSpec(n=n, base_rate=0.15, seed=seed))
    rng = np.random.default_rng([seed, _STREAM])
    merchants = NEW if new_merchants else KNOWN
    rows = []
    for i, (income, ratio) in enumerate(
        zip(borrowers["monthly_inc"], borrowers["debt_ratio"])
    ):
        month = _month(rng, float(income), min(float(ratio), 0.4) * float(income))
        for k in rng.permutation(len(month)):
            category, amount = month[k]
            opaque = bool(rng.uniform() < opaque_rate)
            text = _describe(rng, category, amount > 0, opaque, merchants)
            rows.append((i, amount, text, category, opaque))
    columns = ["applicant", "amount", "description", "category", "opaque"]
    return Statements(pd.DataFrame(rows, columns=columns))
