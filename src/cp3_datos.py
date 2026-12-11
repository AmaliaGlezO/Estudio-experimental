import hashlib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

DATA_PATH = "data/ai4i2020.csv"  # Ajusta a tu archivo de la CP 3
SEED = 42

# 1. Hash SHA-256 para trazabilidad del dataset
with open(DATA_PATH, "rb") as f:
    file_hash = hashlib.sha256(f.read()).hexdigest()
print(f"SHA-256: {file_hash}")

# 2. Carga y auditoría inicial
df = pd.read_csv(DATA_PATH)
print("Dimensiones (filas, columnas):", df.shape)
print("\nTipos de datos:\n", df.dtypes)
print("\nValores nulos por columna:\n", df.isna().sum())
print("\nFilas duplicadas exactas:", df.duplicated().sum())

# 3. Definición explícita de target y exclusión de columnas con riesgo de fuga/IDs
target_col = "Machine failure"
leakage_or_id_cols = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]

feature_cols = [c for c in df.columns if c != target_col and c not in leakage_or_id_cols]
print("\nFeatures seleccionadas:", feature_cols)
print("\nDistribución del target:\n", df[target_col].value_counts(dropna=False))
print("\nProporción de clase positiva:", df[target_col].mean())

# 4. Partición estratificada inicial (80% train / 20% test)
X = df[feature_cols].copy()
y = df[target_col].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")