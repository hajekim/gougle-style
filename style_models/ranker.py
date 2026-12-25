"""Stage 2 LightGBM Ranker with Isotonic Probability Calibration for Decision Model handoff."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from eval.metrics import binary_log_loss, expected_calibration_error


class CalibratedLightGBMRanker:
    """Trains LightGBM on T2 Stage-1 hard negatives and calibrates probabilities on T3."""

    def __init__(self, feature_cols: list[str], *, random_state: int = 42) -> None:
        self.feature_cols = list(feature_cols)
        self.random_state = random_state
        self.model = lgb.LGBMClassifier(
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50_000,
            colsample_bytree=0.85,
            subsample=0.85,
            min_child_samples=25,
            random_state=random_state,
            verbose=-1,
        )
        self.calibrator = IsotonicRegression(y_min=1e-4, y_max=0.9999, out_of_bounds="clip")
        self.is_calibrated = False

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        *,
        label_col: str = "label",
    ) -> dict[str, Any]:
        x_tr = train_df[self.feature_cols]
        y_tr = train_df[label_col].to_numpy(dtype=np.int32)
        x_va = val_df[self.feature_cols]
        y_va = val_df[label_col].to_numpy(dtype=np.int32)

        self.model.fit(
            x_tr,
            y_tr,
            eval_set=[(x_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )

        raw_va_prob = self.model.predict_proba(x_va)[:, 1]
        raw_ece = expected_calibration_error(y_va, raw_va_prob)
        raw_ll = binary_log_loss(y_va, raw_va_prob)

        # Fit Isotonic calibrator on T3 validation set
        self.calibrator.fit(raw_va_prob, y_va)
        self.is_calibrated = True
        cal_va_prob = self.calibrator.transform(raw_va_prob)
        cal_ece = expected_calibration_error(y_va, cal_va_prob)
        cal_ll = binary_log_loss(y_va, cal_va_prob)

        imp = self.model.booster_.feature_importance(importance_type="gain")
        total_imp = float(np.sum(imp)) or 1.0
        importance_map = {
            col: round(float(val) / total_imp, 4)
            for col, val in sorted(zip(self.feature_cols, imp), key=lambda kv: kv[1], reverse=True)
        }
        return {
            "best_iteration": int(self.model.best_iteration_ or self.model.n_estimators),
            "val_raw_ece": raw_ece,
            "val_calibrated_ece": cal_ece,
            "val_raw_logloss": raw_ll,
            "val_calibrated_logloss": cal_ll,
            "feature_importance_gain_share": importance_map,
        }

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[self.feature_cols])[:, 1].astype(np.float64)

    def predict_calibrated(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw(df)
        if not self.is_calibrated:
            return raw
        return self.calibrator.transform(raw).astype(np.float64)
