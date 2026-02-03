from typing import Iterable, Optional, Union, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import confusion_matrix

class WhiteBox(BaseEstimator, ClassifierMixin):
    """
    A scikit-learn compatible wrapper around LightGBM for binary classification.
    Includes a helper evaluation method.
    """

    def __init__(self, n_estimators=100, learning_rate=0.1, num_leaves=31, verbose=-1, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.verbose = verbose
        self.random_state = random_state
        self.model = None
        self.categorical_features = None
        self.category_mappings = {}

    def _preprocess(self, X: pd.DataFrame) -> pd.DataFrame:
        """Forward-fill 'apgar_score' column if it exists."""
        X = X.copy()
        if "apgar_score" in X.columns:
            X["apgar_score"] = X["apgar_score"].ffill()
        for col, categories in self.category_mappings.items():
            X[col] = X[col].astype("category")
            X[col] = X[col].cat.set_categories(categories)
            
        return X

    def fit(self, X: pd.DataFrame, y, categorical_features=None, eval_set=None):
        """Train the LightGBM model with preprocessing."""

        self.categorical_features = categorical_features or []
        for col in self.categorical_features:
            X[col] = X[col].astype("category")
            self.category_mappings[col] = X[col].cat.categories

        X = self._preprocess(X)

        if eval_set is not None:
            eval_set = [(self._preprocess(X_eval), y_eval) for X_eval, y_eval in eval_set]

        self.model = LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            verbose=self.verbose,
            random_state=self.random_state
        )
        self.model.fit(
            X, y,
            categorical_feature=categorical_features,
            eval_set=eval_set,
            callbacks=[early_stopping(stopping_rounds=10)]
        )
        return self

    def predict(self, X: pd.DataFrame):
        """Predict class labels (0/1)."""
        check_is_fitted(self, "model")
        X = self._preprocess(X)
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame):
        """Predict probability estimates."""
        check_is_fitted(self, "model")
        X = self._preprocess(X)
        return self.model.predict_proba(X)

    def fit_predict(self, X: pd.DataFrame, y, categorical_features=None, eval_set=None):
        """Fit and return predictions."""
        self.fit(X, y, categorical_features=categorical_features, eval_set=eval_set)
        return self.predict(X)

    #### END MODIFY THIS METHOD
    ### CREATE HELPER METHODS IF NEEDED
    ### NOTE THAT THE METHODS YOU CREATE SHOULD START WITH AN UNDERSCORE (_)