import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Handles all data preprocessing steps:
      - Identifies numeric vs categorical columns
      - Drops high-cardinality columns (e.g. free-text IDs)
      - Imputes missing values
      - Encodes categorical features with OneHotEncoder
      - Scales numeric features with StandardScaler
      - Encodes target labels for classification tasks
    """

    def __init__(self, max_categorical_cardinality: int = 50):
        self.max_categorical_cardinality = max_categorical_cardinality
        self.column_transformer: Optional[ColumnTransformer] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.numeric_features: List[str] = []
        self.categorical_features: List[str] = []
        self.high_cardinality_features: List[str] = []
        self.feature_names_out: List[str] = []
        self.is_fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        task_type: str = "classification",
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Fit the preprocessor on training data and return transformed arrays."""
        X = X.copy()
        self._identify_feature_types(X)

        # Remove high-cardinality columns before fitting
        if self.high_cardinality_features:
            X = X.drop(columns=self.high_cardinality_features, errors="ignore")

        self.column_transformer = self._build_transformer()
        X_transformed = self.column_transformer.fit_transform(X)
        self.feature_names_out = self._get_feature_names()
        self.is_fitted = True

        # Transform target
        y_transformed: Optional[np.ndarray] = None
        if y is not None:
            if task_type == "classification":
                self.label_encoder = LabelEncoder()
                y_transformed = self.label_encoder.fit_transform(y.astype(str))
            else:
                y_transformed = y.values.astype(float)

        return X_transformed, y_transformed

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform new data using the fitted preprocessor."""
        if not self.is_fitted:
            raise RuntimeError("DataPreprocessor has not been fitted yet.")
        X = X.copy()
        if self.high_cardinality_features:
            cols_to_drop = [c for c in self.high_cardinality_features if c in X.columns]
            X = X.drop(columns=cols_to_drop, errors="ignore")
        return self.column_transformer.transform(X)

    def inverse_transform_target(self, y: np.ndarray) -> np.ndarray:
        """Decode encoded class labels back to original values."""
        if self.label_encoder is not None:
            return self.label_encoder.inverse_transform(y)
        return y

    @property
    def classes_(self) -> Optional[np.ndarray]:
        if self.label_encoder is not None:
            return self.label_encoder.classes_
        return None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _identify_feature_types(self, X: pd.DataFrame) -> None:
        self.numeric_features = X.select_dtypes(include=["number"]).columns.tolist()

        cat_cols = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        self.categorical_features = []
        self.high_cardinality_features = []

        for col in cat_cols:
            n_unique = int(X[col].nunique())
            if n_unique <= self.max_categorical_cardinality:
                self.categorical_features.append(col)
            else:
                self.high_cardinality_features.append(col)

        logger.info(
            "Feature types — numeric: %d, categorical: %d, dropped (high cardinality): %d",
            len(self.numeric_features),
            len(self.categorical_features),
            len(self.high_cardinality_features),
        )

    def _build_transformer(self) -> ColumnTransformer:
        transformers = []

        if self.numeric_features:
            num_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("numeric", num_pipe, self.numeric_features))

        if self.categorical_features:
            cat_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ),
                ]
            )
            transformers.append(("categorical", cat_pipe, self.categorical_features))

        return ColumnTransformer(transformers=transformers, remainder="drop")

    def _get_feature_names(self) -> List[str]:
        feature_names: List[str] = []
        for name, transformer, features in self.column_transformer.transformers_:
            if name == "numeric":
                feature_names.extend(features)
            elif name == "categorical":
                try:
                    ohe: OneHotEncoder = transformer.named_steps["encoder"]
                    ohe_names = ohe.get_feature_names_out(features)
                    feature_names.extend(ohe_names.tolist())
                except Exception:
                    feature_names.extend(features)
        return feature_names
