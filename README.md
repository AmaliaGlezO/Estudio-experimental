# Proyecto 2 — Predicción experimental de fallas industriales

Este proyecto responde si una regresión logística puede detectar fallas industriales mejor que una estrategia trivial utilizando `data/ai4i2020.csv`.

## Problema y alcance

- Unidad de análisis: una observación individual de operación de máquina.
- Variable objetivo: `Machine failure` (`0` normal, `1` falla).
- Características utilizadas: `Type`, temperaturas del aire y del proceso, velocidad rotacional, torque y desgaste de herramienta.
- Alcance: estudio predictivo descriptivo sobre AI4I 2020. No demuestra causalidad ni extrapola automáticamente a otras plantas o máquinas.

Antes del modelado se excluyen `UDI` y `Product ID` por ser identificadores, y `TWF`, `HDF`, `PWF`, `OSF` y `RNF` por ser modos específicos de falla asociados directamente al objetivo y representar posible fuga de información.

## Diseño experimental

- Semilla: `SEED = 42`.
- División: 80% entrenamiento y 20% prueba estratificados.
- Entrenamiento: 8,000 registros.
- Prueba: 2,000 registros reservados hasta la evaluación final.
- Validación: cinco pliegues con `StratifiedKFold` sobre entrenamiento.
- Preprocesamiento dentro de `Pipeline`: imputación mediana, indicador de ausencia, one-hot encoding de `Type`, y `RobustScaler`.
- Winsorización IQR comparada como variante opcional.
- Baseline trivial: `DummyClassifier(strategy="most_frequent")`.
- Modelo principal: regresión logística con `class_weight="balanced"`.
- Selección final: mayor PR-AUC media en validación; resultado: `logreg_sin_winsor`, `C=0.1`.

Todo ajuste de imputación, codificación, escalado, regularización y umbral se realiza dentro de validación o entrenamiento. El conjunto de prueba no se utiliza para seleccionar modelo o umbral.

## Métricas y resultados

PR-AUC es la métrica principal por el desbalance de la clase positiva. Se complementa con recall, precision, F1, ROC-AUC y matriz de confusión.

### Validación cruzada

| Modelo | PR-AUC | Recall | Precision | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| DummyClassifier | 0.0339 ± 0.0003 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logística con winsorización | 0.3372 ± 0.0393 | 0.7345 ± 0.0537 | 0.0962 ± 0.0043 | 0.1701 ± 0.0079 | 0.8107 ± 0.0204 |
| Logística sin winsorización | 0.4487 ± 0.0266 | 0.7934 ± 0.0900 | 0.1363 ± 0.0093 | 0.2325 ± 0.0174 | 0.8960 ± 0.0190 |

La variante sin winsorización fue superior en PR-AUC. La comparación pareada obtuvo una diferencia media de `-0.1114`, `p=0.0084` e intervalo 95% `[-0.1753, -0.0475]`.

### Evaluación final

Configuración congelada: `logreg_sin_winsor`, `C=0.1` y umbral `0.650`, seleccionado solo con `X_train` mediante costo relativo `FN=20` y `FP=1`.

| Métrica | Resultado |
|---|---:|
| PR-AUC | 0.3828 |
| ROC-AUC | 0.9061 |
| Recall | 0.7500 |
| Precision | 0.2277 |
| F1 | 0.3493 |
| Costo | 513.0 |

Matriz de confusión en prueba:

- Verdaderos negativos: 1,759.
- Falsos positivos: 173.
- Falsos negativos: 17.
- Verdaderos positivos: 51.

El modelo supera al baseline, pero conserva una precisión limitada y numerosas falsas alarmas.

### Desglose por `Type`

| Type | n | Fallas | PR-AUC | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|
| L | 1,170 | 38 | 0.3109 | 0.7368 | 0.1830 | 0.2932 |
| M | 616 | 25 | 0.5816 | 0.7600 | 0.3585 | 0.4872 |
| H | 214 | 5 | 0.5230 | 0.8000 | 0.2222 | 0.3478 |

## Diagnósticos y límites

- Prueba de permutación: PR-AUC real `0.4487`, nulo máximo `0.0522`, `p=0.0099`.
- Curva de aprendizaje: convergencia moderada entre entrenamiento y validación.
- Limitación principal: el modelo produce muchas falsas alarmas, con especial concentración en `Type=L`.
- Limitación temporal: el dataset no contiene seguimiento longitudinal real ni identificación continua de máquina.
- Después del despliegue pueden aparecer data drift y concept drift. Conviene monitorear las distribuciones de entrada, tasa de fallas, recall, precision y costo por subgrupo.

## Instalación

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Ejecución

```powershell
python -m src.experimentos
python -m src.diagnostico_y_umbral
python -m src.evaluacion
```

## Estructura

```text
.
├── data/ai4i2020.csv
├── notebooks/01_exploracion_validacion_datos.ipynb
├── src/
│   ├── config.py
│   ├── pipeline.py
│   ├── experimentos.py
│   ├── diagnostico_y_umbral.py
│   └── evaluacion.py
├── outputs/
│   ├── experimentos.jsonl
│   └── figuras/
├── Informe.md
├── requirements.txt
└── README.md
```

.