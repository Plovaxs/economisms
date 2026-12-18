"""Every economic task named in the request, and what this repository has on each (protocol 3).

A task is `benchmarked` only if an arena problem measures it. The related findings are pointers to
`docs/RESULTS_AND_LIMITATIONS.md`; they used other rules and do not enter an assignment.
"""

from __future__ import annotations

from dataclasses import dataclass

BENCHMARKED = "benchmarked"
RELATED = "related_evidence_only"
NOT_STUDIED = "not_studied"
STATUSES = (BENCHMARKED, RELATED, NOT_STUDIED)


@dataclass(frozen=True)
class Task:
    id: str
    name: str
    status: str
    problems: tuple[str, ...] = ()
    related: tuple[str, ...] = ()
    note: str = ""


TASKS: tuple[Task, ...] = (
    Task(
        "inflation",
        "Inflation prediction (CPI)",
        BENCHMARKED,
        ("n1_inflation", "e_inflation"),
        ("Finding 18", "Finding 31", "Finding 35"),
        "N1: next month's annualised CPI inflation, 18 countries (BIS); E: US CPI, exploratory.",
    ),
    Task(
        "ppi",
        "PPI forecasting",
        NOT_STUDIED,
        note="No producer-price series in the data snapshots.",
    ),
    Task(
        "gdp_growth",
        "GDP growth forecasting",
        RELATED,
        related=("Finding 13",),
        note="A feature of the recession studies; Finding 13 is a look-ahead fix, not a benchmark.",
    ),
    Task(
        "recession",
        "Economic recession prediction",
        BENCHMARKED,
        ("e_recession",),
        ("Finding 3", "Finding 11", "Finding 12", "Finding 14", "Finding 35"),
        "US recession within the horizon (classification); exploratory, 14 positive test months.",
    ),
    Task(
        "financial_crisis",
        "Financial crisis projection",
        RELATED,
        related=("Finding 25", "Finding 26", "Finding 27"),
        note="Studied in the simulated economy only; no real crisis-prediction benchmark.",
    ),
    Task(
        "stochastic_forecasting",
        "Stochastic (distributional) forecasting",
        RELATED,
        related=("Finding 5", "Finding 31"),
        note="The arena records CRPS and 90% coverage of every regression model; no own task.",
    ),
    Task(
        "interest_rate",
        "Interest rate forecasting",
        RELATED,
        related=("Finding 16",),
        note="Policy rules fitted to the federal funds rate; no benchmark across families.",
    ),
    Task(
        "monetary_policy",
        "Monetary policy analysis",
        RELATED,
        related=("Finding 16",),
        note="Rule comparison and simulation, not model selection.",
    ),
    Task("exchange_rate", "Exchange rate forecasting", NOT_STUDIED, note="No exchange-rate data."),
    Task(
        "stock_market",
        "Stock market forecasting (excess return)",
        BENCHMARKED,
        ("n3_return", "e_market_return"),
        ("Finding 24", "Finding 35"),
        "N3: next month's excess return, 3 regions, 12 US industries; E: US market, exploratory.",
    ),
    Task(
        "volatility",
        "Financial volatility estimation",
        BENCHMARKED,
        ("n2_volatility", "e_volatility"),
        ("Finding 15", "Finding 17", "Finding 35"),
        "N2: next month's log realised volatility, same 15 portfolios; E: S&P 500, exploratory.",
    ),
    Task(
        "sovereign_debt", "Sovereign debt risk", RELATED, related=("Finding 27",), note="Simulated."
    ),
    Task(
        "credit_risk",
        "Credit risk prediction",
        RELATED,
        related=("Finding 29",),
        note="Bank block fit.",
    ),
    Task("liquidity_risk", "Liquidity risk", RELATED, related=("Finding 25",), note="Simulated."),
    Task(
        "systemic_risk",
        "Financial systemic risk",
        RELATED,
        related=("Finding 25", "Finding 26", "Finding 27"),
        note="Simulated economy and early-warning composites, not a benchmark.",
    ),
    Task("commodity", "Commodity price forecasting", NOT_STUDIED, note="No commodity data."),
    Task(
        "unemployment",
        "Unemployment forecasting",
        NOT_STUDIED,
        note="Used as an input in other studies, never as an arena target.",
    ),
    Task("consumer_behaviour", "Consumer behaviour", NOT_STUDIED, note="No household micro data."),
    Task("sentiment", "Economic sentiment analysis", NOT_STUDIED, note="No text data."),
    Task(
        "portfolio_risk",
        "Portfolio risk estimation (VaR, ES)",
        RELATED,
        related=("Finding 15", "Finding 17"),
        note="VaR backtests of classical models; no deep or hybrid model compared.",
    ),
    Task(
        "asset_allocation",
        "Asset allocation",
        RELATED,
        related=("Finding 25", "Finding 32"),
        note="Simulated allocation rules and a decision-focused portfolio, not a benchmark.",
    ),
    Task(
        "scenario_analysis",
        "Macroeconomic scenario analysis",
        RELATED,
        related=("Finding 26", "Finding 27", "Finding 28"),
        note="The simulated economy; scenarios are not forecasts and have no test window.",
    ),
    Task("regime_detection", "Economic regime detection", NOT_STUDIED, note="No labelled regimes."),
    Task("capital_flows", "Capital flow forecasting", NOT_STUDIED, note="No capital-flow data."),
)


def by_id(task_id: str) -> Task:
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"unknown task {task_id!r}; known: {', '.join(t.id for t in TASKS)}")


def problems_of(task_id: str) -> tuple[str, ...]:
    return by_id(task_id).problems
