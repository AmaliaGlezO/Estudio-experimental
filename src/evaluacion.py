import datetime
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from .config import C_FINAL, MODELO_FINAL, UMBRAL_FINAL, FIGURES_DIR, OUTPUTS_DIR, SEED, calcular_sha256
    from .diagnostico_y_umbral import costo_operacional
    from .experimentos import cargar_y_particionar, registrar_experimento
    from .pipeline import obtener_modelos
except ImportError:
    from config import C_FINAL, MODELO_FINAL, UMBRAL_FINAL, FIGURES_DIR, OUTPUTS_DIR, SEED, calcular_sha256
    from diagnostico_y_umbral import costo_operacional
    from experimentos import cargar_y_particionar, registrar_experimento
    from pipeline import obtener_modelos


def metricas_en_umbral(y_true, y_prob, umbral: float, costo_fn: float = 20.0, costo_fp: float = 1.0) -> dict:
    """Calcula métricas y matriz de confusión para un umbral dado."""
    y_pred = (y_prob >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    pr_auc = None
    roc_auc = None
    if np.unique(np.asarray(y_true)).size >= 2:
        pr_auc = float(average_precision_score(y_true, y_prob))
        roc_auc = float(roc_auc_score(y_true, y_prob))

    return {
        "umbral": float(umbral),
        "n": int(len(y_true)),
        "positivos_reales": int(np.sum(y_true == 1)),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "costo_total": costo_operacional(y_true, y_pred, costo_fn=costo_fn, costo_fp=costo_fp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def guardar_figuras(y_test, y_prob, y_pred, umbral: float, out_dir=FIGURES_DIR) -> dict:
    """Guarda matriz de confusión y curvas PR/ROC en archivos independientes."""
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["Normal (0)", "Falla (1)"],
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title(f"Matriz de confusión (umbral={umbral:.3f})")
    fig.tight_layout()
    ruta_confusion = out_dir / "matriz_confusion_test.png"
    fig.savefig(ruta_confusion, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    PrecisionRecallDisplay.from_predictions(
        y_test,
        y_prob,
        name=MODELO_FINAL,
        ax=ax,
    )
    ax.set_title("Curva Precision-Recall (Test)")
    fig.tight_layout()
    ruta_pr = out_dir / "curva_precision_recall_test.png"
    fig.savefig(ruta_pr, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    RocCurveDisplay.from_predictions(
        y_test,
        y_prob,
        name=MODELO_FINAL,
        ax=ax,
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title("Curva ROC (Test)")
    fig.tight_layout()
    ruta_roc = out_dir / "curva_roc_test.png"
    fig.savefig(ruta_roc, dpi=150)
    plt.close(fig)

    rutas = {
        "matriz_confusion": str(ruta_confusion),
        "curva_precision_recall": str(ruta_pr),
        "curva_roc": str(ruta_roc),
    }
    print("\nFiguras guardadas:")
    for ruta in rutas.values():
        print(" ", ruta)
    return rutas


def evaluar_por_subgrupo_type(X_test: pd.DataFrame, y_test: pd.Series,
                             y_prob: np.ndarray, umbral: float) -> list:
    """Desglosa el desempeño en prueba por variante L, M o H."""
    filas = []
    if "Type" not in X_test.columns:
        print("No existe la columna Type en las variables de prueba.")
        return filas

    print("\n[Desglose en prueba por subgrupo Type]")
    for tipo in sorted(X_test["Type"].dropna().unique().tolist(), key=str):
        mascara = X_test["Type"].eq(tipo).to_numpy()
        y_sub = y_test.to_numpy()[mascara]
        p_sub = y_prob[mascara]

        if len(y_sub) == 0:
            continue

        if np.unique(y_sub).size < 2:
            m = metricas_en_umbral(y_sub, p_sub, umbral=umbral)
            m.update({
                "subgrupo_type": str(tipo),
                "auc_no_definida": True,
                "nota": "El subgrupo no contiene ambas clases.",
            })
            filas.append(m)
            print(
                f"  Type={tipo} | n={len(y_sub):4d} | fallas={int(y_sub.sum())} | "
                "PR-AUC/ROC-AUC no definidos"
            )
            continue

        m = metricas_en_umbral(y_sub, p_sub, umbral=umbral)
        m.update({"subgrupo_type": str(tipo), "auc_no_definida": False})
        filas.append(m)
        print(
            f"  Type={tipo} | n={m['n']:4d} | fallas={m['positivos_reales']:3d} | "
            f"PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | "
            f"Recall={m['recall']:.4f} | Precision={m['precision']:.4f} | "
            f"F1={m['f1']:.4f} | TP={m['tp']}, FN={m['fn']}, FP={m['fp']}"
        )
    return filas


def correr_evaluacion_final(nombre_modelo: str = MODELO_FINAL, umbral: float = UMBRAL_FINAL):
    X_train, X_test, y_train, y_test = cargar_y_particionar()
    modelo_final = clone(obtener_modelos()[nombre_modelo])
    modelo_final.fit(X_train, y_train)

    y_prob_test = modelo_final.predict_proba(X_test)[:, 1]
    y_pred_test = (y_prob_test >= umbral).astype(int)

    res_global = metricas_en_umbral(y_test, y_prob_test, umbral=umbral)
    print(f"=== EVALUACIÓN FINAL ÚNICA EN X_TEST ({nombre_modelo}, umbral={umbral:.3f}) ===")
    print(
        f"PR-AUC: {res_global['pr_auc']:.4f} | ROC-AUC: {res_global['roc_auc']:.4f} | "
        f"Recall: {res_global['recall']:.4f} | Precision: {res_global['precision']:.4f} | "
        f"F1: {res_global['f1']:.4f} | Costo: {res_global['costo_total']:.1f}"
    )
    print(
        f"Matriz de confusión -> TN={res_global['tn']}, FP={res_global['fp']}, "
        f"FN={res_global['fn']}, TP={res_global['tp']}"
    )

    rutas_figuras = guardar_figuras(y_test, y_prob_test, y_pred_test, umbral=umbral)
    subgrupos = evaluar_por_subgrupo_type(X_test, y_test, y_prob_test, umbral=umbral)

    registrar_experimento(
        {
            "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
            "datos_sha256": calcular_sha256(),
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "seed": SEED,
            "bloque": "evaluacion_final_unica_test",
            "modelo": nombre_modelo,
            "C_final": C_FINAL,
            "umbral": float(umbral),
            "umbral_origen": "ajustado con X_train mediante costo FN=20/FP=1",
            "metricas_globales_test": res_global,
            "metricas_subgrupos_type": subgrupos,
            "figuras": rutas_figuras,
        }
    )


if __name__ == "__main__":
    correr_evaluacion_final(nombre_modelo=MODELO_FINAL, umbral=UMBRAL_FINAL)