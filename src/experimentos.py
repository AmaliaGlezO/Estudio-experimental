import datetime
import json
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.metrics import (
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

try:
    from .config import (
        COLS_EXCLUIR,
        CV_FOLDS,
        DATA_PATH,
        FIGURES_DIR,
        LOG_PATH,
        OUTPUTS_DIR,
        SEED,
        TARGET_COL,
        TEST_SIZE,
        calcular_sha256,
    )
    from .pipeline import obtener_modelos
except ImportError:
    from config import (
        COLS_EXCLUIR,
        CV_FOLDS,
        DATA_PATH,
        FIGURES_DIR,
        LOG_PATH,
        OUTPUTS_DIR,
        SEED,
        TARGET_COL,
        TEST_SIZE,
        calcular_sha256,
    )
    from pipeline import obtener_modelos


def cargar_y_particionar():
    """Carga datos y separa prueba 20% sin modificar el conjunto reservado."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    y = df[TARGET_COL].astype(int)
    X = df.drop(columns=[TARGET_COL, *COLS_EXCLUIR])

    faltantes_features = set(COLS_EXCLUIR).difference(df.columns)
    faltantes_features.discard(TARGET_COL)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=SEED,
    )
    return X_train, X_test, y_train, y_test


def registrar_experimento(entrada: dict) -> None:
    """Agrega una línea JSON al registro experimental."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as archivo:
        archivo.write(json.dumps(entrada, ensure_ascii=False) + "\n")


def t_corregida_nadeau_bengio(d: np.ndarray, n_train: int, n_val: int):
    """Prueba t pareada corregida por solapamiento entre pliegues."""
    d = np.asarray(d, dtype=float)
    k = len(d)
    if k < 2:
        raise ValueError("Se requieren al menos dos pliegues para la prueba pareada.")

    varianza = np.var(d, ddof=1)
    error_estandar = np.sqrt((1 / k + n_val / n_train) * varianza)
    if error_estandar == 0:
        return 0.0, 1.0, (0.0, 0.0)

    t_stat = float(np.mean(d) / error_estandar)
    p_val = float(2 * stats.t.sf(abs(t_stat), df=k - 1))
    margen = stats.t.ppf(0.975, df=k - 1) * error_estandar
    intervalo = (
        float(np.mean(d) - margen),
        float(np.mean(d) + margen),
    )
    return t_stat, p_val, intervalo


def correr_validacion_cruzada():
    """Evalúa todos los modelos en los mismos pliegues y registra métricas por pliegue."""
    X_train, X_test, y_train, y_test = cargar_y_particionar()
    sha256_datos = calcular_sha256()

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    scoring = {
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "recall": make_scorer(recall_score, zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }

    modelos = obtener_modelos()
    resultados_cv = {}

    for nombre, modelo in modelos.items():
        res = cross_validate(
            modelo,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=-1,
            error_score="raise",
        )
        resultados_cv[nombre] = res

        metricas_por_pliegue = {
            metrica: res[f"test_{metrica}"].tolist()
            for metrica in scoring
        }

        resumen = {}
        print(f"\n{nombre}")
        for metrica, valores in metricas_por_pliegue.items():
            media = float(np.mean(valores))
            desviacion = float(np.std(valores, ddof=1))
            minimo = float(np.min(valores))
            maximo = float(np.max(valores))
            resumen[f"{metrica}_media"] = media
            resumen[f"{metrica}_desviacion"] = desviacion
            resumen[f"{metrica}_min"] = minimo
            resumen[f"{metrica}_max"] = maximo
            print(
                f"  {metrica}: media={media:.4f} | std={desviacion:.4f} | "
                f"min={minimo:.4f} | max={maximo:.4f} | pliegues={valores}"
            )

        registrar_experimento({
            "tipo": "validacion_cruzada_por_pliegue",
            "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
            "datos_sha256": sha256_datos,
            "dataset_path": str(DATA_PATH),
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "seed": SEED,
            "test_size": TEST_SIZE,
            "train_shape": list(X_train.shape),
            "test_shape": list(X_test.shape),
            "cv": {
                "tipo": "StratifiedKFold",
                "n_splits": CV_FOLDS,
                "shuffle": True,
                "random_state": SEED,
            },
            "modelo": nombre,
            "excluded_cols": list(COLS_EXCLUIR),
            "metricas_por_pliegue": metricas_por_pliegue,
            "resumen": resumen,
        })

        # Guardar figura boxplot por pliegue
        plt.figure(figsize=(10, 6))
        plt.boxplot([valores for valores in metricas_por_pliegue.values()],
                    labels=[f"{metrica}" for metrica in scoring.keys()])
        plt.title(f"Distribución de métricas por pliegue - {nombre}")
        plt.ylabel("Valor de la métrica")
        plt.xlabel("Métricas")
        plt.grid(axis='y')
        plt.savefig(OUTPUTS_DIR / f"boxplot_metricas_{nombre}.png")
        plt.close()

    resumen_comparativo = pd.DataFrame([
        {
            "modelo": nombre,
            **{
                f"{metrica}_{estadistico}": (
                    float(np.mean(resultados_cv[nombre][f"test_{metrica}"]))
                    if estadistico == "media"
                    else float(np.std(resultados_cv[nombre][f"test_{metrica}"], ddof=1))
                    if estadistico == "std"
                    else float(np.min(resultados_cv[nombre][f"test_{metrica}"]))
                    if estadistico == "min"
                    else float(np.max(resultados_cv[nombre][f"test_{metrica}"]))
                )
                for metrica in scoring
                for estadistico in ("media", "std", "min", "max")
            },
        }
        for nombre in resultados_cv
    ])
    print("\nComparación sobre los mismos pliegues:")
    print(resumen_comparativo.to_string(index=False))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    etiquetas = list(resultados_cv)
    datos_pr_auc = [resultados_cv[nombre]["test_pr_auc"] for nombre in etiquetas]
    ax.boxplot(datos_pr_auc, labels=etiquetas, showmeans=True)
    ax.set_ylabel("PR-AUC por pliegue")
    ax.set_title("Comparación de modelos — validación cruzada estratificada")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    ruta_boxplot = FIGURES_DIR / "comparacion_modelos_pr_auc.png"
    fig.savefig(ruta_boxplot, dpi=150)
    plt.close(fig)
    print("Boxplot guardado:", ruta_boxplot)

    registrar_experimento({
        "tipo": "comparacion_modelos_cv",
        "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
        "datos_sha256": sha256_datos,
        "seed": SEED,
        "cv_folds": CV_FOLDS,
        "metricas": list(scoring),
        "resultados": resumen_comparativo.to_dict(orient="records"),
        "figura": str(ruta_boxplot),
    })

    nombres_registrados = set(resultados_cv)
    if {"logreg_winsor", "logreg_sin_winsor"}.issubset(nombres_registrados):
        diff_pr = (
            resultados_cv["logreg_winsor"]["test_pr_auc"]
            - resultados_cv["logreg_sin_winsor"]["test_pr_auc"]
        )
        n_val = len(y_train) // CV_FOLDS
        n_train_efectivo = len(y_train) - n_val
        t_cor, p_cor, ic = t_corregida_nadeau_bengio(
            diff_pr,
            n_train_efectivo,
            n_val,
        )

        comparacion = {
            "tipo": "comparacion_pareada",
            "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
            "datos_sha256": sha256_datos,
            "metricas": "pr_auc",
            "modelo_a": "logreg_winsor",
            "modelo_b": "logreg_sin_winsor",
            "diferencia_por_pliegue": diff_pr.tolist(),
            "diferencia_media": float(diff_pr.mean()),
            "t_corregida": t_cor,
            "p_valor": p_cor,
            "ic95": list(ic),
        }
        registrar_experimento(comparacion)

        print(
            "\nAblación winsorización PR-AUC: "
            f"diff={diff_pr.mean():+.4f}, t={t_cor:.3f}, "
            f"p={p_cor:.4f}, IC95%=[{ic[0]:.4f}, {ic[1]:.4f}]"
        )

    print("\nConjunto de prueba reservado:", X_test.shape)


if __name__ == "__main__":
    correr_validacion_cruzada()