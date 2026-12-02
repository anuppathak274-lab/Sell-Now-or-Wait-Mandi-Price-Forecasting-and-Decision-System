"""SHAP values for the 2-week forecast with LightGBM.

NOT RUN where this project was built (no network to install lightgbm / shap), so treat it as a
starting point and fix any version issue on your machine:

    pip install lightgbm shap
    python run_pipeline.py          # creates artifacts/advisor.joblib first
    python extras/shap_lightgbm_example.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lightgbm as lgb
import matplotlib.pyplot as plt
import shap

from mandi.config import FIGURES
from mandi.features import make_xy
from mandi.service import Advisor

feat = Advisor.load().feat
X, y, usable = make_xy(feat, 2)                      # 2-week horizon
model = lgb.LGBMRegressor(objective="quantile", alpha=0.5, n_estimators=300, learning_rate=0.05,
                          num_leaves=15, min_child_samples=30, random_state=0)
model.fit(X[usable], y[usable])                       # crop / market are pandas categories: used natively

explainer = shap.TreeExplainer(model)
values = explainer(X[usable].tail(500))
shap.plots.beeswarm(values, show=False, max_display=15)
FIGURES.mkdir(parents=True, exist_ok=True)
plt.savefig(FIGURES / "shap_beeswarm.png", dpi=160, bbox_inches="tight")
print("saved", FIGURES / "shap_beeswarm.png")
