import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

try:
    # Ejecución como paquete: python -m src.pipelyne
    from .config import C_FINAL, CAT_COLS, NUM_COLS, SEED
except ImportError:
    # Ejecución directa de módulos dentro de src.
    from config import C_FINAL, CAT_COLS, NUM_COLS, SEED


class IQRWinsorizer(BaseEstimator, TransformerMixin):
    """Recorta valores extremos usando límites IQR aprendidos solo en entrenamiento."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise ValueError("IQRWinsorizer requiere una matriz bidimensional.")

        q1 = np.nanpercentile(X_arr, 25, axis=0)
        q3 = np.nanpercentile(X_arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        self.n_features_in_ = X_arr.shape[1]
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise ValueError("IQRWinsorizer requiere una matriz bidimensional.")
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Se esperaban {self.n_features_in_} columnas, "
                f"pero se recibieron {X_arr.shape[1]}."
            )
        return np.clip(X_arr, self.lower_, self.upper_)


def construir_preprocesador(usar_winsor: bool = True) -> ColumnTransformer:
    """Construye el preprocesamiento encapsulado para evitar fuga de datos."""
    pasos_num = []

    # Primero limitar extremos y después imputar/escalar, para que los límites
    # no estén influidos por el escalado y los ausentes no bloqueen el recorte.
    if usar_winsor:
        pasos_num.append(("winsor", IQRWinsorizer(factor=1.5)))
    pasos_num.extend([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", RobustScaler()),
    ])

    num_pipe = Pipeline(pasos_num)
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(NUM_COLS)),
            ("cat", cat_pipe, list(CAT_COLS)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def obtener_modelos() -> dict[str, Pipeline | DummyClassifier]:
    """Devuelve el baseline trivial y los modelos lineales para comparación."""
    return {
        "baseline_trivial": DummyClassifier(strategy="most_frequent", random_state=SEED),
        "logreg_winsor": Pipeline([
            ("prep", construir_preprocesador(usar_winsor=True)),
            ("clf", LogisticRegression(
                C=C_FINAL,
                class_weight="balanced",
                max_iter=1000,
                random_state=SEED,
            )),
        ]),
        "logreg_sin_winsor": Pipeline([
            ("prep", construir_preprocesador(usar_winsor=False)),
            ("clf", LogisticRegression(
                C=C_FINAL,
                class_weight="balanced",
                max_iter=1000,
                random_state=SEED,
            )),
        ]),
    }