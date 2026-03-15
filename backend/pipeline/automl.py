import logging
import os
import time
from typing import Any, Callable, Dict, Optional

import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from config import settings
from pipeline.feature_selector import FeatureSelector
from pipeline.model_selector import ModelSelector
from pipeline.preprocessor import DataPreprocessor

logger = logging.getLogger(__name__)


class AutoMLPipeline:
    """
    Orchestrates the full AutoML pipeline:
      1. Train/test split
      2. Data preprocessing  (imputation, encoding, scaling)
      3. Feature selection    (univariate statistical tests)
      4. Model selection      (cross-validated comparison of multiple algorithms)
      5. Hyperparameter tuning (RandomizedSearchCV on top-3 candidates)
      6. Final evaluation     (held-out test set)
    """

    def __init__(
        self,
        task_type: str = "classification",
        test_size: float = 0.2,
        random_state: int = 42,
        cv_folds: int = 5,
        n_iter: int = 20,
    ):
        self.task_type = task_type
        self.test_size = test_size
        self.random_state = random_state

        self.preprocessor = DataPreprocessor(
            max_categorical_cardinality=settings.MAX_CATEGORICAL_CARDINALITY
        )
        self.feature_selector = FeatureSelector(
            k=settings.MAX_FEATURES_KBEST, task_type=task_type
        )
        self.model_selector = ModelSelector(
            task_type=task_type,
            cv=cv_folds,
            n_iter=n_iter,
            random_state=random_state,
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(
        self,
        df: pd.DataFrame,
        target_col: str,
        progress_callback: Optional[Callable[[str, int], None]] = None,
    ) -> Dict[str, Any]:
        """Execute the end-to-end pipeline and return a results dict."""
        t0 = time.time()

        # ---- Validate ----
        X = df.drop(columns=[target_col])
        y = df[target_col]

        if X.shape[1] == 0:
            raise ValueError("No feature columns available after removing the target.")
        if len(df) < 10:
            raise ValueError("Dataset too small (minimum 10 rows required).")

        if self.task_type == "classification":
            n_classes = y.nunique()
            if n_classes < 2:
                raise ValueError("Classification requires at least 2 distinct classes.")
            if n_classes > 50:
                raise ValueError(
                    f"Too many unique classes ({n_classes}). Consider using regression."
                )

        # ---- Split ----
        _cb(progress_callback, "Splitting data…", 5)
        try:
            stratify = y if self.task_type == "classification" else None
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=stratify,
            )
        except ValueError:
            # Fallback: no stratification (e.g. some class has only 1 sample)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=self.random_state
            )

        # ---- Preprocess ----
        _cb(progress_callback, "Preprocessing data…", 10)
        X_train_prep, y_train_enc = self.preprocessor.fit_transform(
            X_train, y_train, self.task_type
        )
        X_test_prep = self.preprocessor.transform(X_test)

        if self.task_type == "classification":
            y_test_enc = self.preprocessor.label_encoder.transform(y_test.astype(str))
        else:
            y_test_enc = y_test.values.astype(float)

        feature_names = self.preprocessor.feature_names_out

        # ---- Feature selection ----
        _cb(progress_callback, "Selecting features…", 15)
        X_train_sel, selected_features = self.feature_selector.fit_transform(
            X_train_prep, y_train_enc, feature_names
        )
        X_test_sel = self.feature_selector.transform(X_test_prep)

        # ---- Model selection + tuning ----
        _cb(progress_callback, "Comparing models…", 20)
        training_info = self.model_selector.fit(
            X_train_sel, y_train_enc, progress_callback=progress_callback
        )

        # ---- Evaluation ----
        _cb(progress_callback, "Evaluating best model on test set…", 85)
        evaluation = self.model_selector.evaluate(
            X_test_sel, y_test_enc, feature_names=selected_features
        )

        training_time = round(time.time() - t0, 2)

        # ---- Assemble results ----
        metric_keys = {
            "accuracy", "precision", "recall", "f1", "roc_auc",
            "mae", "mse", "rmse", "r2", "mape",
        }
        results: Dict[str, Any] = {
            "status": "completed",
            "task_type": self.task_type,
            "best_model": training_info["best_model_name"],
            "best_params": training_info["best_params"],
            "model_comparison": training_info["model_comparison"],
            "metrics": {k: v for k, v in evaluation.items() if k in metric_keys},
            "feature_importance": evaluation.get("feature_importance", []),
            "selected_features": selected_features,
            "confusion_matrix": evaluation.get("confusion_matrix"),
            "roc_curve": evaluation.get("roc_curve"),
            "predictions": evaluation.get("predictions"),
            "training_time": training_time,
            "dataset_info": {
                "total_rows": len(df),
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "original_features": int(X.shape[1]),
                "selected_features": len(selected_features),
            },
        }

        _cb(progress_callback, "Training complete!", 100)
        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, job_id: str) -> str:
        """Persist the fitted pipeline to disk and return the file path."""
        model_dir = os.path.join(settings.MODELS_DIR, job_id)
        os.makedirs(model_dir, exist_ok=True)

        payload = {
            "preprocessor": self.preprocessor,
            "feature_selector": self.feature_selector,
            "model": self.model_selector.best_model,
            "task_type": self.task_type,
            "selected_features": self.feature_selector.selected_feature_names,
        }

        model_path = os.path.join(model_dir, "pipeline.pkl")
        joblib.dump(payload, model_path)
        logger.info("Pipeline saved → %s", model_path)
        return model_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cb(
    callback: Optional[Callable[[str, int], None]], message: str, progress: int
) -> None:
    if callback:
        callback(message, progress)
