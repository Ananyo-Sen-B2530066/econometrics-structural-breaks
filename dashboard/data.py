"""Data loading and derived metrics for the Structural Breaks dashboard.

Everything shown in the app is read from the saved experiment outputs in
``results/`` and ``outputs/tables/``. The app does not rerun any simulations.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import math
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = ROOT / "outputs" / "tables"


# ---------------------------------------------------------------------------
# Simulation scenarios
# ---------------------------------------------------------------------------

SCENARIO_ORDER = [
    "S1_no_break",
    "S2_intercept_break",
    "S3_slope_break",
    "S4_multiple_breaks",
    "S5_variance_break",
]

SCENARIO_META = {
    "S1_no_break": {
        "code": "S1",
        "label": "No break",
        "tagline": "Stable regression",
        "description": (
            "A stable regression with no change in intercept or slope. "
            "The detector should select zero breaks."
        ),
        "dgp": "α = 2 · β = 0.5 · σ = 1",
    },
    "S2_intercept_break": {
        "code": "S2",
        "label": "Intercept break",
        "tagline": "One level shift",
        "description": (
            "The intercept jumps from 2 to 5 at observation 150. "
            "The slope stays at 0.5 throughout."
        ),
        "dgp": "α: 2 → 5 · β = 0.5 · σ = 1",
    },
    "S3_slope_break": {
        "code": "S3",
        "label": "Slope break",
        "tagline": "One relationship shift",
        "description": (
            "The slope steepens from 0.5 to 1.2 at observation 150. "
            "The intercept stays at 2."
        ),
        "dgp": "α = 2 · β: 0.5 → 1.2 · σ = 1",
    },
    "S4_multiple_breaks": {
        "code": "S4",
        "label": "Multiple breaks",
        "tagline": "Two coefficient changes",
        "description": (
            "Two coefficient changes at observations 100 and 200: intercepts "
            "2 → 5 → 3 and slopes 0.5 → 1.2 → 0.3."
        ),
        "dgp": "α: 2 → 5 → 3 · β: 0.5 → 1.2 → 0.3",
    },
    "S5_variance_break": {
        "code": "S5",
        "label": "Variance break",
        "tagline": "Noise changes, coefficients do not",
        "description": (
            "Only the error variance changes at observation 150, from σ = 0.5 "
            "to σ = 2. There is no regression-coefficient break."
        ),
        "dgp": "α = 2 · β = 0.5 · σ: 0.5 → 2",
    },
}


def _parse_breakpoints(value: object) -> list[int]:
    """Parse the saved ``breakpoints`` strings, e.g. ``[np.int64(82), 139]``."""
    if pd.isna(value):
        return []
    text = str(value).replace("np.int64", "").replace("(", "").replace(")", "")
    return [int(number) for number in re.findall(r"\d+", text)]


@lru_cache(maxsize=None)
def scenario_frame(name: str) -> pd.DataFrame:
    """Return one saved representative sample for a simulation scenario."""
    return pd.read_csv(DATA_DIR / f"{name}.csv")


def _regime_breaks(frame: pd.DataFrame) -> list[int]:
    regimes = frame["regime"].to_numpy()
    return [
        index
        for index in range(1, len(regimes))
        if regimes[index] != regimes[index - 1]
    ]


_bai_results = pd.read_csv(TABLES_DIR / "bai_perron_results.csv")
_bai_results["points"] = _bai_results["breakpoints"].apply(_parse_breakpoints)
_bai_selected = (
    _bai_results.loc[_bai_results.groupby("scenario")["BIC"].idxmin()]
    .set_index("scenario")
)

for _scenario in SCENARIO_ORDER:
    _sample = scenario_frame(_scenario)
    _selected = _bai_selected.loc[_scenario]
    SCENARIO_META[_scenario]["true_breaks"] = _regime_breaks(_sample)
    SCENARIO_META[_scenario]["selected_breaks"] = list(_selected["points"])
    SCENARIO_META[_scenario]["selected_break_count"] = int(_selected["breaks"])


# ---------------------------------------------------------------------------
# Monte Carlo results
# ---------------------------------------------------------------------------

MC_RAW = pd.read_csv(RESULTS_DIR / "monte_carlo_raw.csv")
MC_RAW["bai_correct_count"] = MC_RAW["bai_correct_count"].astype(bool)

MC_SUMMARY = pd.read_csv(TABLES_DIR / "monte_carlo_summary.csv")
MC_SUMMARY["scenario_label"] = MC_SUMMARY["scenario"].map(
    lambda name: f'{SCENARIO_META[name]["code"]} · {SCENARIO_META[name]["label"]}'
)

MC_BREAK_SHARES = (
    pd.crosstab(MC_RAW["scenario"], MC_RAW["bai_break_count"], normalize="index")
    .reindex(index=SCENARIO_ORDER, columns=[0, 1, 2, 3, 4], fill_value=0.0)
)
MC_BREAK_COUNTS = (
    pd.crosstab(MC_RAW["scenario"], MC_RAW["bai_break_count"])
    .reindex(index=SCENARIO_ORDER, columns=[0, 1, 2, 3, 4], fill_value=0)
)


# ---------------------------------------------------------------------------
# Robustness results
# ---------------------------------------------------------------------------

RB_RAW = pd.read_csv(RESULTS_DIR / "robustness_raw.csv")
RB_RAW["bai_correct"] = RB_RAW["bai_correct"].astype(bool)

FACTOR_ORDER = [
    "Sample_Size",
    "Error_Variance",
    "Break_Magnitude",
    "Break_Location",
]

FACTOR_META = {
    "Sample_Size": {
        "label": "Sample size",
        "short": "n",
        "question": "Does more data make the break easier to find?",
        "x_title": "Observations (n)",
        "levels": [100, 300, 500],
        "finding": (
            "Count accuracy is already 97.5% at n = 100 and reaches 100% at "
            "n = 300 and 500. The main cost of a larger sample is computation: "
            "the DP fit grows from about 1 ms to 7 ms."
        ),
    },
    "Error_Variance": {
        "label": "Error noise",
        "short": "σ",
        "question": "Does noise blur the location of a break?",
        "x_title": "Error standard deviation (σ)",
        "levels": [0.5, 1.0, 2.0, 3.0],
        "finding": (
            "Count accuracy barely moves (98.5–99.5%), but location error rises "
            "from 0.0 to 3.1 observations as σ goes from 0.5 to 3. Noise costs "
            "precision more than detection."
        ),
    },
    "Break_Magnitude": {
        "label": "Break magnitude",
        "short": "Δα",
        "question": "How large does a shift need to be?",
        "x_title": "Intercept shift (Δα)",
        "levels": [0.5, 1.0, 2.0, 4.0],
        "finding": (
            "At a 0.5-unit shift, the detector gets the count right only 73% of "
            "the time and its average location error is 11.6 observations. From "
            "1.0 upward, accuracy is about 98–99.5% and error falls to 0.04 "
            "observations at 4.0."
        ),
    },
    "Break_Location": {
        "label": "Break location",
        "short": "τ",
        "question": "Does it matter where the break falls?",
        "x_title": "Break location (share of sample)",
        "levels": [0.25, 0.5, 0.75],
        "finding": (
            "A midpoint break is slightly harder than a quarter or "
            "three-quarter break in this run (98.5% vs 100%), but location "
            "error is similar (0.15–0.20 observations). With 200 replications, "
            "a 1–2 point difference is within sampling noise."
        ),
    },
}


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total == 0:
        return (math.nan, math.nan)
    proportion = successes / total
    denominator = 1 + (z**2 / total)
    centre = (proportion + z**2 / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            (proportion * (1 - proportion) / total) + (z**2 / (4 * total**2))
        )
        / denominator
    )
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def _level_for(experiment: str, row: pd.Series) -> float:
    if experiment == "Sample_Size":
        return float(row["n"])
    if experiment == "Error_Variance":
        return float(row["sigma"])
    if experiment == "Break_Magnitude":
        return float(row["magnitude"])
    return float(row["location"])


def format_level(experiment: str, value: float) -> str:
    if experiment == "Sample_Size":
        return f"{int(value)}"
    if experiment == "Error_Variance":
        return f"{value:g}"
    if experiment == "Break_Magnitude":
        return f"{value:g}"
    return f"{value:.0%}"


_rb_rows: list[dict[str, object]] = []
for _keys, _group in RB_RAW.groupby(
    ["experiment", "n", "sigma", "magnitude", "location"], sort=False
):
    _experiment, _n, _sigma, _magnitude, _location = _keys
    _successes = int(_group["bai_correct"].sum())
    _total = len(_group)
    _lower, _upper = wilson_interval(_successes, _total)
    _row = pd.Series(
        {
            "n": _n,
            "sigma": _sigma,
            "magnitude": _magnitude,
            "location": _location,
        }
    )
    _rb_rows.append(
        {
            "experiment": _experiment,
            "n": _n,
            "sigma": _sigma,
            "magnitude": _magnitude,
            "location": _location,
            "level": _level_for(_experiment, _row),
            "level_label": format_level(_experiment, _level_for(_experiment, _row)),
            "correct_rate": _successes / _total,
            "correct_lower": _lower,
            "correct_upper": _upper,
            "conditional_mae": _group["bai_error"].mean(),
            "avg_time": _group["bai_time"].mean(),
            "replications": _total,
        }
    )

RB_SUMMARY = pd.DataFrame(_rb_rows)
RB_SUMMARY["experiment"] = pd.Categorical(
    RB_SUMMARY["experiment"], categories=FACTOR_ORDER, ordered=True
)
RB_SUMMARY = RB_SUMMARY.sort_values(["experiment", "level"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Indian CPI application
# ---------------------------------------------------------------------------

CPI = pd.read_csv(DATA_DIR / "india_cpi_cleaned.csv", parse_dates=["date"])
CPI = CPI.sort_values("date").reset_index(drop=True)
CPI["growth"] = CPI["log_cpi"].diff() * 100

CPI_BREAK_DATE = pd.Timestamp("2020-04-01")

_growth = CPI.loc[CPI["growth"].notna(), ["date", "growth"]].copy()
_growth_time = np.arange(len(_growth))
_trend_slope, _trend_intercept = np.polyfit(_growth_time, _growth["growth"], 1)
_growth["trend"] = _trend_intercept + _trend_slope * _growth_time
CPI_GROWTH_TREND = _growth

CPI_CHOW = pd.read_csv(TABLES_DIR / "chow_dp_comparison.csv")
CPI_SENSITIVITY = pd.read_csv(TABLES_DIR / "minimum_segment_sensitivity.csv")
CPI_SERIAL = pd.read_csv(TABLES_DIR / "serial_correlation_diagnostics.csv")
CPI_REAL_RESULTS = pd.read_csv(TABLES_DIR / "real_world_final_results.csv")

CHOW_STATISTIC = float(CPI_CHOW.loc[0, "Test Statistic / Criterion"])
CHOW_P_VALUE = float(CPI_CHOW.loc[0, "p-value"])
CPI_BIC = float(CPI_CHOW.loc[1, "Test Statistic / Criterion"])

CPI_SERIAL["evidence"] = -np.log10(CPI_SERIAL["Adjusted p-value"].clip(lower=1e-300))

CPI_STATIONARITY = [
    {
        "series": "Log CPI",
        "verdict": "Non-stationary",
        "note": "Plausibly I(1)",
        "tone": "warn",
    },
    {
        "series": "Δ log CPI",
        "verdict": "Stationary",
        "note": "Plausibly I(0)",
        "tone": "good",
    },
]


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------

def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def number(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}"


def ms(value: float) -> str:
    return f"{value * 1000:.1f} ms"
