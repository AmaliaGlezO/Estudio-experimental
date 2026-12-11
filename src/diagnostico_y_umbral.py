import datetime
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    TunedThresholdClassifierCV,
    learning_curve,
    permutation_test_score,
)
import matplotlib.pyplot as plt

try:
    from .config import CV_FOLDS, FIGURES_DIR, MODELO_FINAL, SEED, calcular_sha256
    from .experimentos import cargar_y_particionar, registrar_experimento
    from .pipeline import obtener_modelos
except ImportError:
    from config import CV_FOLDS, FIGURES_DIR, MODELO_FINAL, SEED, calcular_sha256
    from experimentos import cargar_y_particionar, registrar_experimento
    from pipeline import obtener_modelos


def costo_operacional(y_true, y_pred, costo_fn: float = 20.0, costo_fp: float = 1.0) -> float:
    """Calcula costo total ponderado: no detectar falla (FN) vs. alarma/inspección (FP)."""
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(costo_fn * fn + costo_fp * fp)


def ejecutar_prueba_permutacion(modelo, X_train, y_train, cv, n_permutations: int = 100):
    """Evalúa si PR-AUC supera la distribución nula con etiquetas permutadas."""
    score_real, scores_perm, p_value = permutation_test_score(
        clone(modelo),
        X_train,
        y_train,
        cv=cv,
        scoring="average_precision",
        n_permutations=n_permutations,
        random_state=SEED,
        n_jobs=-1,
    )
    print(
        f"[Permutación] PR-AUC real: {score_real:.4f} | "
        f"Nula media: {scores_perm.mean():.4f} (máx: {scores_perm.max():.4f}) | "
        f"p-valor: {p_value:.4f}"
    )
    return score_real, scores_perm, p_value


def ejecutar_curva_aprendizaje(modelo, X_train, y_train, cv):
    """Diagnostica comportamiento al aumentar el volumen de datos de entrenamiento."""
    train_sizes, train_scores, val_scores = learning_curve(
        clone(modelo),
        X_train,
        y_train,
        cv=cv,
        train_sizes=np.linspace(0.15, 1.0, 6),
        scoring="average_precision",
        random_state=SEED,
        n_jobs=-1,
    )
    print("\n[Curva de aprendizaje — PR-AUC]")
    for n_obs, tr_s, va_s in zip(train_sizes, train_scores, val_scores):
        print(
            f"  n={int(n_obs):4d} | "
            f"Entrenamiento: {tr_s.mean():.4f} ± {tr_s.std():.4f} | "
            f"Validación: {va_s.mean():.4f} ± {va_s.std():.4f}"
        )
    # Guardar curva de aprendizaje
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ruta_curva = FIGURES_DIR / "curva_aprendizaje.png"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(train_sizes, train_scores.mean(axis=1), marker="o", label="Entrenamiento")
    ax.fill_between(
        train_sizes,
        train_scores.mean(axis=1) - train_scores.std(axis=1),
        train_scores.mean(axis=1) + train_scores.std(axis=1),
        alpha=0.15,
    )
    ax.plot(train_sizes, val_scores.mean(axis=1), marker="o", label="Validación")
    ax.fill_between(
        train_sizes,
        val_scores.mean(axis=1) - val_scores.std(axis=1),
        val_scores.mean(axis=1) + val_scores.std(axis=1),
        alpha=0.15,
    )
    ax.set_xlabel("Número de observaciones de entrenamiento")
    ax.set_ylabel("PR-AUC")
    ax.set_title("Curva de aprendizaje")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta_curva, dpi=150)
    plt.close(fig)
    print("Figura guardada:", ruta_curva)
    return train_sizes, train_scores, val_scores


def ajustar_umbral_en_entrenamiento(modelo, X_train, y_train, cv, costo_fn: float = 20.0, costo_fp: float = 1.0):
    """Ajusta el umbral usando validación interna sobre X_train (sin tocar X_test)."""
    scorer_costo = make_scorer(
        lambda y_t, y_p: costo_operacional(y_t, y_p, costo_fn=costo_fn, costo_fp=costo_fp),
        greater_is_better=False,
    )
    tunador = TunedThresholdClassifierCV(
        estimator=clone(modelo),
        scoring=scorer_costo,
        cv=cv,
        thresholds=np.linspace(0.05, 0.95, 91),
        random_state=SEED,
    )
    tunador.fit(X_train, y_train)

    # Estimación fuera de muestra dentro de X_train mediante pliegues estratificados
    rec_05, prec_05, f1_05, costo_05 = [], [], [], []
    rec_opt, prec_opt, f1_opt, costo_opt = [], [], [], []

    for idx_tr, idx_va in cv.split(X_train, y_train):
        X_tr, y_tr = X_train.iloc[idx_tr], y_train.iloc[idx_tr]
        X_va, y_va = X_train.iloc[idx_va], y_train.iloc[idx_va]

        est_base = clone(modelo).fit(X_tr, y_tr)
        prob_va = est_base.predict_proba(X_va)[:, 1]
        pred_05 = (prob_va >= 0.50).astype(int)

        est_opt = TunedThresholdClassifierCV(
            estimator=clone(modelo),
            scoring=scorer_costo,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
            thresholds=np.linspace(0.05, 0.95, 91),
            random_state=SEED,
        ).fit(X_tr, y_tr)
        pred_opt = est_opt.predict(X_va)

        for lista_r, lista_p, lista_f, lista_c, preds in [
            (rec_05, prec_05, f1_05, costo_05, pred_05),
            (rec_opt, prec_opt, f1_opt, costo_opt, pred_opt),
        ]:
            lista_r.append(recall_score(y_va, preds, zero_division=0))
            lista_p.append(precision_score(y_va, preds, zero_division=0))
            lista_f.append(f1_score(y_va, preds, zero_division=0))
            lista_c.append(costo_operacional(y_va, preds, costo_fn=costo_fn, costo_fp=costo_fp))

    print(
        f"\n[Umbral en validación — costo_FN={costo_fn}, costo_FP={costo_fp}] "
        f"Umbral seleccionado (ajuste final en train): {tunador.best_threshold_:.3f}"
    )
    print(
        f"  Umbral 0.500 -> Recall: {np.mean(rec_05):.4f}, Precision: {np.mean(prec_05):.4f}, "
        f"F1: {np.mean(f1_05):.4f}, Costo medio/pliegue: {np.mean(costo_05):.1f}"
    )
    print(
        f"  Umbral tune  -> Recall: {np.mean(rec_opt):.4f}, Precision: {np.mean(prec_opt):.4f}, "
        f"F1: {np.mean(f1_opt):.4f}, Costo medio/pliegue: {np.mean(costo_opt):.1f}"
    )

    return tunador, {
        "umbral_05": {"recall": rec_05, "precision": prec_05, "f1": f1_05, "costo": costo_05},
        "umbral_tune": {"recall": rec_opt, "precision": prec_opt, "f1": f1_opt, "costo": costo_opt},
    }


def ajustar_regularizacion_en_entrenamiento(modelo, X_train, y_train, cv):
    """Selecciona C de LogisticRegression mediante PR-AUC interna sobre X_train."""
    buscador = GridSearchCV(
        estimator=clone(modelo),
        param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
        scoring="average_precision",
        cv=cv,
        refit=True,
        n_jobs=-1,
        return_train_score=True,
    )
    buscador.fit(X_train, y_train)

    resultados = pd.DataFrame(buscador.cv_results_)
    print("\n[Selección de C — solo X_train]")
    for _, fila in resultados.iterrows():
        print(
            f"  C={fila['param_clf__C']!s:>5} | PR-AUC="
            f"{fila['mean_test_score']:.4f} ± {fila['std_test_score']:.4f}"
        )

    mejor_C = float(buscador.best_params_["clf__C"])
    print(f"  Mejor C seleccionado: {mejor_C}")
    return buscador.best_estimator_, mejor_C, resultados


def main():
    X_train, X_test, y_train, y_test = cargar_y_particionar()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    print(f"Conjunto de entrenamiento reservado para diagnósticos: {X_train.shape}")
    print(f"Conjunto de prueba intacto y sin utilizar: {X_test.shape}")

    modelos = obtener_modelos()
    modelo_objetivo = modelos[MODELO_FINAL]

    modelo_regularizado, mejor_C, resultados_C = ajustar_regularizacion_en_entrenamiento(
        modelo_objetivo, X_train, y_train, cv=cv
    )

    score_real, _, p_val = ejecutar_prueba_permutacion(
        modelo_regularizado, X_train, y_train, cv=cv, n_permutations=100
    )
    _, train_scores, val_scores = ejecutar_curva_aprendizaje(
        modelo_regularizado, X_train, y_train, cv=cv
    )
    tunador, metrics_umbral = ajustar_umbral_en_entrenamiento(
        modelo_regularizado, X_train, y_train, cv=cv, costo_fn=20.0, costo_fp=1.0
    )

    registrar_experimento(
        {
            "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
            "datos_sha256": calcular_sha256(),
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "seed": SEED,
            "bloque": "diagnostico_y_umbral",
            "modelo": MODELO_FINAL,
            "modelo_seleccionado_por": "mayor PR-AUC media en validación cruzada",
            "permutacion_pr_auc_real": float(score_real),
            "permutacion_p_valor": float(p_val),
            "curva_aprendizaje_val_pr_auc_por_tamano": val_scores.mean(axis=1).tolist(),
            "umbral_seleccionado_train": float(tunador.best_threshold_),
            "metricas_umbral_pliegues": metrics_umbral,
            "C_seleccionado": mejor_C,
        }
    )


if __name__ == "__main__":
    main()