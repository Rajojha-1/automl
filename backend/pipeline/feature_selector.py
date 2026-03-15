import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, f_regression

logger = logging.getLogger(__name__)


class FeatureSelector:
    """
    Selects the top-k most relevant features using univariate statistical tests:
      - Classification: F-score (ANOVA) via f_classif
      - Regression: F-score via f_regression
    Falls back gracefully when the dataset has fewer features than k.
    """

    def __init__(self, k: int = 30, task_type: str = "classification"):
        self.k = k
        self.task_type = task_type
        self.selector: Optional[SelectKBest] = None
        self.selected_feature_names: List[str] = []
        self.feature_scores: Dict[str, float] = {}
        self.is_fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """Fit the selector and return (selected X, selected feature names)."""
        n_features = X.shape[1]

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]

        k = min(self.k, n_features)
        score_func = f_classif if self.task_type == "classification" else f_regression

        self.selector = SelectKBest(score_func=score_func, k=k)
        X_selected = self.selector.fit_transform(X, y)

        selected_mask = self.selector.get_support()
        self.selected_feature_names = [
            name for name, sel in zip(feature_names, selected_mask) if sel
        ]

        # Store per-feature scores for reporting
        scores = self.selector.scores_
        if scores is not None:
            self.feature_scores = {
                name: float(score)
                for name, score in zip(feature_names, scores)
                if not np.isnan(score)
            }

        logger.info(
            "Feature selection: kept %d / %d features", len(self.selected_feature_names), n_features
        )
        self.is_fitted = True
        return X_selected, self.selected_feature_names

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("FeatureSelector has not been fitted yet.")
        return self.selector.transform(X)
