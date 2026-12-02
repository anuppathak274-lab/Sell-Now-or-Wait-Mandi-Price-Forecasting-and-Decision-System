"""Central configuration. Every tunable number in the project lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# ---------------------------------------------------------------- scope
CROPS = ["Tomato", "Onion", "Potato"]

# market -> state. Extend this when you add mandis from real Agmarknet data.
MARKETS = {
    "Azadpur": "Delhi",
    "Lasalgaon": "Maharashtra",
    "Agra": "Uttar Pradesh",
    "Bengaluru": "Karnataka",
    "Kolkata": "West Bengal",
}

# Regexes that map the many spellings found in raw Agmarknet exports to one
# canonical name (matched case-insensitively). Add your own as you meet them.
COMMODITY_PATTERNS = {
    "Tomato": r"tomato",
    "Onion": r"onion|pyaz",
    "Potato": r"potato|aloo",
}
MARKET_PATTERNS = {
    "Azadpur": r"azadpur",
    "Lasalgaon": r"lasalgaon",
    "Agra": r"^\s*agra",
    "Bengaluru": r"bengaluru|bangalore",
    "Kolkata": r"kolkata|calcutta",
}

# ---------------------------------------------------------------- forecasting
HORIZONS = [1, 2, 3, 4]          # weeks ahead
TEST_START = "2023-01-01"        # backtest begins here
RETRAIN_EVERY_WEEKS = 13         # how often the model is refit in the backtest
CALIBRATION_WEEKS = 26           # most recent weeks held out to calibrate intervals
ALPHA = 0.2                      # 1 - ALPHA = nominal interval coverage (80 %)

# ---------------------------------------------------------------- decision layer
# ILLUSTRATIVE DEFAULTS. Replace with figures you can cite (cold-storage tariffs,
# NHB / state horticulture reports, field survey of spoilage) before you present
# money-saved numbers as anything more than a simulation.
STORAGE = {
    "Tomato": {"spoilage_pct_per_week": 4.0, "storage_rs_per_qtl_per_week": 20.0},
    "Onion": {"spoilage_pct_per_week": 1.0, "storage_rs_per_qtl_per_week": 6.0},
    "Potato": {"spoilage_pct_per_week": 0.4, "storage_rs_per_qtl_per_week": 8.0},
}
INTEREST_RATE_ANNUAL = 0.12     # opportunity cost of money tied up in stock
MIN_GAIN_PCT = 0.02             # waiting must beat selling now by at least 2 %

# probability that waiting beats selling now, required before we say WAIT
RISK_PROFILES = {"Cautious": 0.75, "Balanced": 0.65, "Risk-taking": 0.55}
DEFAULT_RISK = "Balanced"
