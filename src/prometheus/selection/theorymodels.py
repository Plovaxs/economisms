"""Theory models (protocol section 3 and 8.2): restricted specifications named by economic theory.

Each is a small regression (or a fixed identity) on the channels a theory names, read from the
panel's window: lag 0 is the decision period, lag k the period k earlier. They are fitted on the
training part only and go through the same selection as every other model. Availability channels
are listed with the inputs they flag, so a zeroed missing value is not read as a value.

Notes on what the panels allow: T01's inputs have no slack measure, so its Phillips curve is the
inertia and supply-shock part of the triangle model; the UIP model is Fama's regression (the
coefficient on the carry is estimated, not set to 1); the debt identity is the one model with no
parameter (its regression form is listed beside it).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from prometheus.arena.v2.problems import Problem

Link = Literal["linear", "logit", "probit", "identity"]


@dataclass(frozen=True)
class Spec:
    panel: str
    name: str
    theory: str
    terms: tuple[tuple[str, int], ...]
    """(channel, lag) pairs; lag 0 is the decision period."""
    link: Link = "linear"


def _lags(channel: str, lags: range) -> tuple[tuple[str, int], ...]:
    return tuple((channel, k) for k in lags)


SPECS: tuple[Spec, ...] = (
    Spec(
        "T01",
        "phillips_triangle_no_slack",
        "Gordon's triangle model without the demand term: inflation inertia and energy prices",
        (("dlog", 0), ("dlog_12", 0), ("fuels_dlog", 0), ("fuels_known", 0)),
    ),
    Spec(
        "T02",
        "okun",
        "Okun's law: the change of unemployment against output growth",
        (("change", 0), ("okun_growth", 0), ("okun_known", 0)),
    ),
    Spec(
        "T03",
        "okun_inverse",
        "Okun's law read the other way: growth against the change of unemployment and the gap",
        (("growth", 0), ("output_gap", 0), ("unemployment_change", 0), ("unemployment_known", 0)),
    ),
    Spec(
        "T04",
        "uip_fama",
        "uncovered interest parity as Fama's regression of depreciation on the carry",
        (("carry", 0), ("carry_known", 0)),
    ),
    Spec(
        "T04",
        "ppp_reversion",
        "purchasing power parity: the rate reverts towards its relative-price level",
        (("ppp_gap", 0), ("ppp_known", 0)),
    ),
    Spec(
        "T05",
        "har",
        "Corsi's heterogeneous autoregression of realised volatility (day, week, month)",
        (("log_rv", 0), ("log_rv_week", 0), ("log_rv_day", 0), ("rv_mean_3", 0)),
    ),
    Spec(
        "T07",
        "taylor_gap_reversion",
        "the short end moves towards the Taylor-rule rate; the curve's slope prices the path",
        (("taylor_gap", 0), ("taylor_known", 0), ("nss_slope", 0), ("nss_known", 0)),
    ),
    *(
        Spec(
            panel,
            "taylor_logit",
            "policy moves against the Taylor gap and the changes of inflation and unemployment",
            (
                ("taylor_gap", 0),
                ("inflation_change", 0),
                ("unemployment_change", 0),
                ("macro_known", 0),
                ("meeting_next", 0),
            ),
            "logit",
        )
        for panel in ("T08_hike", "T08_cut")
    ),
    *(
        Spec(
            panel,
            "schularick_taylor_logit",
            "Schularick and Taylor (2012): five annual lags of real credit growth",
            (*_lags("credit_growth", range(5)), ("credit_known", 0)),
            "logit",
        )
        for panel in ("T09", "T09_lv")
    ),
    Spec(
        "T10",
        "debt_identity",
        "the debt-dynamics identity with this year's terms carried forward: "
        "(r - g) / (1 + g) d - balance",
        (("interest_growth_term", 0), ("balance", 0)),
        "identity",
    ),
    Spec(
        "T10",
        "debt_identity_regression",
        "the same two terms with estimated weights",
        (
            ("interest_growth_term", 0),
            ("dynamics_known", 0),
            ("balance", 0),
            ("balance_known", 0),
        ),
    ),
    Spec(
        "T14",
        "permanent_income",
        "spending follows permanent income: the 12- and 36-month mean growth",
        (("dlog", 0), ("perm_12", 0), ("perm_36", 0)),
    ),
    Spec(
        "T18",
        "yield_curve_probit",
        "Estrella and Mishkin: a probit on the term spread",
        (("term_spread", 0), ("rates_known", 0)),
        "probit",
    ),
    Spec(
        "T18",
        "markov_switching_logit",
        "Hamilton: the filtered probability of the high-variance regime",
        (("ms_stress", 0), ("ms_known", 0)),
        "logit",
    ),
)


def specs(panel: str) -> list[Spec]:
    return [s for s in SPECS if s.panel == panel]


def design(problem: Problem, spec: Spec, rows: np.ndarray) -> np.ndarray:
    names = list(problem.channel_names)
    missing = [c for c, _ in spec.terms if c not in names]
    if missing:
        raise ValueError(f"{spec.panel}/{spec.name}: the panel has no {missing}")
    if max(k for _, k in spec.terms) >= problem.max_lookback:
        raise ValueError(f"{spec.panel}/{spec.name}: a lag reaches past the window")
    out: np.ndarray = np.column_stack(
        [problem.windows[rows, -1 - k, names.index(c)].astype(float) for c, k in spec.terms]
    )
    return out


@dataclass
class Fitted:
    spec: Spec
    predict: Callable[[np.ndarray], np.ndarray]
    validation_loss: float
    coefficients: dict[str, float] = field(default_factory=dict)


def loss(problem: Problem, rows: np.ndarray, forecast: np.ndarray) -> float:
    """Brier score for a classification; for a regression, squared error over each series'
    training variance of the target (the arena's scaling), averaged."""
    y = problem.target[rows]
    if problem.kind == "classification":
        return float(np.mean((forecast - y) ** 2))
    variance = np.ones(len(problem.series_names))
    for s in range(len(problem.series_names)):
        own = problem.target[problem.train][problem.series[problem.train] == s]
        if len(own) > 1 and own.var() > 0:
            variance[s] = own.var()
    return float(np.mean((forecast - y) ** 2 / variance[problem.series[rows]]))


def fit(problem: Problem, spec: Spec) -> Fitted:
    """Fitted on the training part (the identity has nothing to fit)."""
    import statsmodels.api as sm

    classification = problem.kind == "classification"
    if classification != (spec.link in ("logit", "probit")):
        raise ValueError(f"{spec.name}: a {spec.link} model does not fit a {problem.kind}")

    labels = [f"{c}[t-{k}]" if k else c for c, k in spec.terms]
    if spec.link == "identity":
        weights = np.array([1.0, -1.0])

        def identity(rows: np.ndarray) -> np.ndarray:
            out: np.ndarray = design(problem, spec, rows) @ weights
            return out

        coefficients = dict(zip(labels, weights.tolist(), strict=True))
        validation = loss(problem, problem.validation, identity(problem.validation))
        return Fitted(spec, identity, validation, coefficients)

    x = sm.add_constant(design(problem, spec, problem.train), has_constant="add")
    y = problem.target[problem.train]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if spec.link == "linear":
            result: Any = sm.OLS(y, x).fit()
        else:
            link = sm.families.links.Logit() if spec.link == "logit" else sm.families.links.Probit()
            result = sm.GLM(y, x, family=sm.families.Binomial(link=link)).fit()
    beta = np.asarray(result.params, dtype=float)

    def predict(rows: np.ndarray) -> np.ndarray:
        z = sm.add_constant(design(problem, spec, rows), has_constant="add") @ beta
        if spec.link == "linear":
            out: np.ndarray = z
            return out
        if spec.link == "logit":
            logit: np.ndarray = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            return logit
        from scipy.stats import norm

        probit: np.ndarray = norm.cdf(z)
        return probit

    coefficients = dict(zip(["const", *labels], beta.tolist(), strict=True))
    validation = loss(problem, problem.validation, predict(problem.validation))
    return Fitted(spec, predict, validation, coefficients)
