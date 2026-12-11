import hashlib
from pathlib import Path

# Raíz real del proyecto, independientemente del directorio desde el que se ejecute el script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Semillas y partición.
SEED = 42
SEEDS_SENSIBILIDAD = tuple(range(10))
TEST_SIZE = 0.20
CV_FOLDS = 5

# Rutas.
DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOG_PATH = OUTPUTS_DIR / "experimentos.jsonl"
FIGURES_DIR = OUTPUTS_DIR / "figuras"

# Definición del experimento.
TARGET_COL = "Machine failure"
COLS_EXCLUIR = (
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
)

NUM_COLS = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)
CAT_COLS = ("Type",)


# Modelo final seleccionado y criterio de selección.
# Se eligió logreg_sin_winsor porque obtuvo mayor PR-AUC en los mismos 5 pliegues:
# 0.4422 frente a 0.3258 para la variante winsorizada (p=0.0038).
MODELO_FINAL = "logreg_sin_winsor"
CRITERIO_MODELO_FINAL = "mayor PR-AUC media en validación cruzada estratificada"
UMBRAL_FINAL = 0.650  # Congelado con costo FN=20/FP=1 usando solo X_train.
C_FINAL = 0.1          # Mejor C por PR-AUC en GridSearchCV de X_train.


def calcular_sha256(filepath: Path = DATA_PATH) -> str:
    """Calcula el SHA-256 por bloques y falla claramente si el archivo no existe."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {filepath}")

    digest = hashlib.sha256()
    with filepath.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(65536), b""):
            digest.update(bloque)
    return digest.hexdigest()


def obtener_trazabilidad() -> dict:
    """Construye los metadatos mínimos para registrar una ejecución reproducible."""
    return {
        "dataset_path": str(DATA_PATH),
        "dataset_sha256": calcular_sha256(),
        "seed": SEED,
        "seeds_sensibilidad": list(SEEDS_SENSIBILIDAD),
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "target_col": TARGET_COL,
        "excluded_cols": list(COLS_EXCLUIR),
        "numeric_cols": list(NUM_COLS),
        "categorical_cols": list(CAT_COLS),
    }