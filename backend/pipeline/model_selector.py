import logging
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, cross_val_score

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional heavy libraries — graceful fallback if not installed
# ---------------------------------------------------------------------------
try:
    from xgboost import XGBClassifier, XGBRegressor

    _XGBOOST = True
except ImportError:
    _XGBOOST = False
    logger.warning("XGBoost not available — skipping XGBoost models.")

try:
    from lightgbm import LGBMClassifier, LGBMRegressor

    _LIGHTGBM = True
except ImportError:
    _LIGHTGBM = False
    logger.warning("LightGBM not available — skipping LightGBM models.")


# ---------------------------------------------------------------------------
# Model catalogue
# ---------------------------------------------------------------------------

def _build_classification_models() -> Dict[str, Dict]:
    models: Dict[str, Dict] = {
        "LogisticRegression": {
            "model": LogisticRegression(max_iter=1000, random_state=42),
            "params": {
                "C": [0.01, 0.1, 1, 10, 100],
                "solver": ["lbfgs", "liblinear"],
            },
        },
        "RandomForest": {
            "model": RandomForestClassifier(random_state=42, n_jobs=-1),
            "params": {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        },
        "GradientBoosting": {
            "model": GradientBoostingClassifier(random_state=42),
            "params": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 0.9, 1.0],
            },
        },
    }
    if _XGBOOST:
        models["XGBoost"] = {
            "model": XGBClassifier(
                random_state=42, eval_metric="logloss", verbosity=0, n_jobs=-1
            ),
            "params": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 0.9, 1.0],
                "colsample_bytree": [0.8, 0.9, 1.0],
            },
        }
    if _LIGHTGBM:
        models["LightGBM"] = {
            "model": LGBMClassifier(random_state=42, verbose=-1, n_jobs=-1),
            "params": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [-1, 5, 10],
                "num_leaves": [31, 63, 127],
            },
        }
    return models


def _build_regression_models() -> Dict[str, Dict]:
    models: Dict[str, Dict] = {
        "Ridge": {
            "model": Ridge(random_state=42),
            "params": {"alpha": [0.01, 0.1, 1, 10, 100]},
        },
        "RandomForest": {
            "model": RandomForestRegressor(random_state=42, n_jobs=-1),
            "params": {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5, 10],
            },
        },
        "GradientBoosting": {
            "model": GradientBoostingRegressor(random_state=42),
            "params": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7],
            },
        },
    }
    if _XGBOOST:
        models["XGBoost"] = {
            "model": XGBRegressor(random_state=42, verbosity=0, n_jobs=-1),
            "params": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [3, 5, 7],
            },
        }
    if _LIGHTGBM:
        models["LightGBM"] = {
            "model": LGBMRegressor(random_state=42, verbose=-1, n_jobs=-1),
            "params": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_depth": [-1, 5, 10],
            },
        }
    return models


# ---------------------------------------------------------------------------
# ModelSelector
# ---------------------------------------------------------------------------

class ModelSelector:
    """
    Two-phase AutoML model selection:
      Phase 1 — Quick cross-validation on all candidate models.
      Phase 2 — RandomizedSearchCV hyperparameter tuning on the top-3 candidates.
    """

    def __init__(
        self,
        task_type: str = "classification",
        cv: int = 5,
        n_iter: int = 20,
        random_state: int = 42,
    ):
        self.task_type = task_type
        self.cv = cv
        self.n_iter = n_iter
        self.random_state = random_state
        self.best_model = None
        self.best_model_name: Optional[str] = None
        self.best_params: Optional[Dict] = None
        self.model_results: List[Dict] = []

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        progress_callback: Optional[Callable[[str, int], None]] = None,
    ) -> Dict[str, Any]:
        models = (
            _build_classification_models()
            if self.task_type == "classification"
            else _build_regression_models()
        )
        scoring = "f1_weighted" if self.task_type == "classification" else "r2"

        # ---- Phase 1: quick CV ----
        cv_scores: Dict[str, Dict] = {}
        total = len(models)
        for i, (name, cfg) in enumerate(models.items()):
            if progress_callback:
                progress_callback(
                    f"Evaluating {name}…", int(20 + (i / total) * 30)
                )
            try:
                scores = cross_val_score(
                    cfg["model"], X_train, y_train, cv=self.cv, scoring=scoring, n_jobs=-1
                )
                cv_scores[name] = {
                    "cv_mean": float(np.mean(scores)),
                    "cv_std": float(np.std(scores)),
                }
                logger.info("%s CV %s = %.4f ± %.4f", name, scoring, np.mean(scores), np.std(scores))
            except Exception as exc:  # noqa: BLE001
                logger.error("Error evaluating %s: %s", name, exc)
                cv_scores[name] = {"cv_mean": -999.0, "cv_std": 0.0}

        # ---- Phase 2: tune top-3 ----
        sorted_models = sorted(cv_scores.items(), key=lambda x: x[1]["cv_mean"], reverse=True)
        top_n = min(3, len(sorted_models))
        tuned: Dict[str, Dict] = {}
        best_score = -999.0

        for i, (name, cv_info) in enumerate(sorted_models[:top_n]):
            if cv_info["cv_mean"] < 0:
                continue
            if progress_callback:
                progress_callback(f"Tuning {name}…", int(50 + (i / top_n) * 35))
            try:
                cfg = models[name]
                search = RandomizedSearchCV(
                    cfg["model"],
                    cfg["params"],
                    n_iter=min(self.n_iter, 15),
                    cv=self.cv,
                    scoring=scoring,
                    n_jobs=-1,
                    random_state=self.random_state,
                    error_score="raise",
                )
                search.fit(X_train, y_train)
                tuned[name] = {
                    "best_score": float(search.best_score_),
                    "best_params": search.best_params_,
                    "best_estimator": search.best_estimator_,
                }
                if search.best_score_ > best_score:
                    best_score = search.best_score_
                    self.best_model_name = name
                    self.best_model = search.best_estimator_
                    self.best_params = search.best_params_
            except Exception as exc:  # noqa: BLE001
                logger.error("Error tuning %s: %s", name, exc)

        # ---- Compile comparison table ----
        self.model_results = []
        for name, cv_info in sorted_models:
            row: Dict[str, Any] = {
                "model": name,
                "cv_mean": round(cv_info["cv_mean"], 4),
                "cv_std": round(cv_info["cv_std"], 4),
            }
            if name in tuned:
                row["tuned_score"] = round(tuned[name]["best_score"], 4)
                row["best_params"] = tuned[name]["best_params"]
            self.model_results.append(row)

        return {
            "best_model_name": self.best_model_name,
            "best_params": self.best_params,
            "model_comparison": self.model_results,
        }

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if self.best_model is None:
            raise RuntimeError("No model has been fitted yet.")

        y_pred = self.best_model.predict(X_test)
        results: Dict[str, Any] = {}

        if self.task_type == "classification":
            results["accuracy"] = round(float(accuracy_score(y_test, y_pred)), 4)
            results["precision"] = round(
                float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4
            )
            results["recall"] = round(
                float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4
            )
            results["f1"] = round(
                float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
            )

            # ROC-AUC and ROC curve (binary classification only)
            n_classes = len(np.unique(y_test))
            if n_classes == 2 and hasattr(self.best_model, "predict_proba"):
                try:
                    y_prob = self.best_model.predict_proba(X_test)[:, 1]
                    results["roc_auc"] = round(float(roc_auc_score(y_test, y_prob)), 4)
                    fpr, tpr, _ = roc_curve(y_test, y_prob)
                    # Downsample to 200 pts for JSON size
                    step = max(1, len(fpr) // 200)
                    results["roc_curve"] = {
                        "fpr": fpr[::step].tolist(),
                        "tpr": tpr[::step].tolist(),
                        "auc": results["roc_auc"],
                    }
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not compute ROC-AUC: %s", exc)

            results["confusion_matrix"] = confusion_matrix(y_test, y_pred).tolist()
            results["predictions"] = {
                "actual": y_test.tolist() if hasattr(y_test, "tolist") else list(y_test),
                "predicted": y_pred.tolist(),
            }

        else:  # regression
            results["mae"] = round(float(mean_absolute_error(y_test, y_pred)), 4)
            results["mse"] = round(float(mean_squared_error(y_test, y_pred)), 4)
            results["rmse"] = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4)
            results["r2"] = round(float(r2_score(y_test, y_pred)), 4)
            mask = y_test != 0
            if mask.sum() > 0:
                mape = float(
                    np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100
                )
                results["mape"] = round(mape, 4)

            # Downsample predictions for scatter chart
            n = min(500, len(y_test))
            results["predictions"] = {
                "actual": (y_test[:n].tolist() if hasattr(y_test, "tolist") else list(y_test)[:n]),
                "predicted": y_pred[:n].tolist(),
            }

        # Feature importance
        if feature_names:
            fi = self._extract_feature_importance(feature_names)
            if fi:
                results["feature_importance"] = fi

        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract_feature_importance(
        self, feature_names: List[str]
    ) -> Optional[List[Dict[str, Any]]]:
        model = self.best_model
        try:
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
            elif hasattr(model, "coef_"):
                coef = model.coef_
                importances = np.abs(coef).flatten()
            else:
                return None

            min_len = min(len(feature_names), len(importances))
            fi = [
                {"feature": feature_names[i], "importance": round(float(importances[i]), 6)}
                for i in range(min_len)
            ]
            fi.sort(key=lambda x: x["importance"], reverse=True)
            return fi[:20]  # top 20

        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not extract feature importance: %s", exc)
            return None
