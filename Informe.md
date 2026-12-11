Aquí tienes la **plantilla estructural y metodológica detallada** para tu **Informe Final (máx. 5 páginas)** y el **Repositorio Reproducible**, diseñada para integrar todo el ciclo del proyecto (`CP4` + `C7` + `CP5`) sin redactar el texto definitivo, pero dejándote cada sección, orden exacto, ubicación de figuras/tablas y todos los parámetros de justificación listos para rellenar.

---

# PLANTILLA DEL INFORME FINAL (MÁX. 5 PÁGINAS)

**Distribución sugerida de espacio para no pasarte de las 5 páginas:**

* **Página 1:** Encabezado + Sección 1 (Problema, pregunta y alcance) + Sección 2 (Datos, trazabilidad y prevención de fuga).
* **Página 2:** Sección 3 (Protocolo experimental, *baselines* y selección de métrica/umbral) + Tabla 1 (Comparación en validación cruzada).
* **Página 3:** Sección 4 (Diagnósticos del modelo, ajuste dentro de validación y ablaciones) + Figura 1 (Curva de aprendizaje).
* **Página 4:** Sección 5 (Evaluación final única en prueba y análisis por subgrupos) + Figura 2 (Matriz de confusión + Curva PR/ROC) + Tabla 2 (Desglose por `Type`).
* **Página 5:** Sección 6 (Límites, ciclo de vida y respuesta final a la pregunta) + Sección 7 (Trazabilidad del repositorio).

---

## Encabezado (compacto, máx. 6–8 líneas)

* **Título del proyecto:** [Descriptivo, específico al dataset `AI4I 2020` y a la tarea de clasificación binaria].
* **Autor(a) / Asignatura / Fecha / Enlace o identificador del repositorio reproducible:** [URL/ruta + hash SHA-256 del dataset `data/ai4i2020.csv`].

---

## 1. Planteamiento del problema, pregunta experimental y alcance

* **1.1. Contexto operativo y unidad de análisis:**
* *Parámetros a justificar:* Qué representa cada fila (`1` registro operativo de máquina/herramienta), cuál es la variable objetivo (`Machine failure` $\in \{0, 1\}$), qué variables de entrada se usan (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `Type`) y por qué se excluyen identificadores (`UDI`, `Product ID`) y modos de falla específicos (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`).


* **1.2. Pregunta experimental acotada:**
* *Parámetros a justificar:* Formulación verificable (no causal ni genérica) que compare un modelo entrenado sobre variables operativas y `Type` frente a una estrategia trivial bajo un esquema de partición estratificado y métricas acordes al desbalance (~`3.4%`).


* **1.3. Alcance explícito (qué sí y qué no abarca):**
* *Parámetros a justificar:* Naturaleza descriptiva/predictiva dentro de `AI4I 2020` bajo el protocolo definido; ausencia de estructura temporal o agrupamiento por máquina; no inferencia causal ni extrapolación automática a otras plantas.



---

## 2. Datos, trazabilidad y prevención de fuga de información

* **2.1. Resumen e integridad del conjunto de datos (`AI4I 2020`):**
* *Parámetros a justificar:* Dimensiones (`10,000` filas, `14` columnas originales), huella **SHA-256** del archivo crudo, tasa base de fallas (`339` positivas = `3.39%` frente a `9,661` negativas = `96.61%`), verificación de nulos, duplicados y rangos físicos plausibles.


* **2.2. Tratamiento de variables y encapsulamiento sin fuga (`Pipeline`):**
* *Parámetros a justificar:* Por qué cada transformación (`SimpleImputer` con indicador de ausencia, `OneHotEncoder(handle_unknown="ignore")` para `Type`, winsorización IQR o no, y `RobustScaler`) se ajusta **únicamente** dentro de cada partición de entrenamiento (`fit` en train, `transform` en validación/prueba) para impedir fuga de estadísticas.



---

## 3. Protocolo experimental, *baselines* y criterio de evaluación

* **3.1. Esquema de partición y control de aleatoriedad:**
* *Parámetros a justificar:* Semilla fija (`SEED = 42`), partición inicial estratificada `80%` entrenamiento (`8,000` filas) / `20%` prueba (`2,000` filas) bloqueada hasta el final; validación cruzada estratificada (`StratifiedKFold`, `k = 5`) sobre los `8,000` registros de entrenamiento para evaluación interna y comparación pareada.


* **3.2. Justificación de métricas y costo del error:**
* *Parámetros a justificar:* Por qué se descarta *accuracy* como métrica principal (un clasificador trivial alcanza `~96.61%` sin detectar fallas); elección de **PR-AUC** como métrica principal de ranking bajo desbalance extremo, acompañada de `Recall`, `Precision`, `F1` y `ROC-AUC`; justificación de la asimetría de costos (`costo_FN = 20` vs. `costo_FP = 1`).


* **3.3. Modelos de referencia (*baselines*) y candidatos:**
* *Parámetros a justificar:*
1. *Baseline trivial:* `DummyClassifier(strategy="most_frequent")` (demuestra el piso de desempeño: `Recall = 0`, `PR-AUC ≈ 0.0339`).
2. *Baseline lineal interpretable:* `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)` (evaluando tanto la variante con winsorización IQR como sin winsorización sobre los **mismos pliegues**).





> **[INSERTAR TABLA 1: Comparación en Validación Cruzada Estratificada (`n = 8,000`, 5 pliegues)]**
> * *Columnas obligatorias:* Modelo / Variante | `PR-AUC` (media ± std, min–max) | `Recall` (media ± std) | `Precision` (media ± std) | `F1` (media ± std) | `ROC-AUC` (media ± std).
> * *Nota al pie de tabla:* Incluir el resultado de la comparación pareada (`t` corregida de Nadeau-Bengio / intervalo de confianza al 95%) entre variantes para justificar el efecto de la winsorización IQR.
> 
> 

---

## 4. Diagnósticos del modelo, ajuste en validación y selección cerrada

* **4.1. Verificación de aprendizaje real (Prueba de permutación):**
* *Parámetros a justificar:* Resultado de `permutation_test_score` (`100` permutaciones, `PR-AUC` real vs. distribución nula media/máxima y `p-valor = 0.0099`), demostrando que el modelo captura señal real por encima del azar.


* **4.2. Comportamiento con el tamaño de muestra (Curva de aprendizaje):**
* *Parámetros a justificar:* Evolución de `PR-AUC` en entrenamiento y validación desde `n = 960` hasta `n = 6,400`, diagnóstico de sesgo vs. varianza (brecha pequeña entre train y val alrededor de `~0.32`, indicando limitación de frontera lineal más que sobreajuste).



> **[INSERTAR FIGURA 1: Curva de aprendizaje (`learning_curve` en PR-AUC, `n = 960` a `6,400`)]**
> * *Qué debe mostrar la foto:* Curva de entrenamiento y curva de validación con bandas de desviación estándar (`± 1 std`).
> * *Pie de figura:* Explicar brevemente la convergencia de ambas curvas y qué implica sobre la capacidad del modelo lineal.
> 
> 

* **4.3. Ajuste de umbral dentro de validación (sin tocar prueba):**
* *Parámetros a justificar:* Comparación en validación interna (`TunedThresholdClassifierCV` / pliegues internos) entre umbral por defecto (`0.500`) y umbral optimizado por costo (`0.660`), mostrando cómo cambian `Recall`, `Precision`, `F1` y costo medio por pliegue; declaración explícita de qué modelo y umbral quedaron **congelados** antes de evaluar `X_test`.



---

## 5. Evaluación final única en prueba (`X_test`) y análisis por subgrupos

* **5.1. Desempeño global en el conjunto de prueba reservado (`n = 2,000`):**
* *Parámetros a justificar:* Confirmación de que `X_test` (`2,000` instancias, `68` fallas reales) se evaluó **una única vez** sin reajustes posteriores; reporte exacto de `PR-AUC` (`0.2562`), `ROC-AUC` (`0.8440`), `Recall` (`0.5735`), `Precision` (`0.1749`), `F1` (`0.2680`), costo (`764.0`) y conteos completos (`TN = 1748`, `FP = 184`, `FN = 29`, `TP = 39`); discusión de la diferencia entre validación y prueba.



> **[INSERTAR FIGURA 2: Panel compuesto de Evaluación Final en Prueba (`X_test`)]**
> * *Qué debe mostrar la foto (3 subgráficos lado a lado para ahorrar espacio):*
> 1. `outputs/figuras/matriz_confusion_test.png` (conteos absolutos `TN`, `FP`, `FN`, `TP`).
> 2. `outputs/figuras/curva_precision_recall_test.png` (mostrando el punto operativo del umbral `0.660` y la línea base `0.034`).
> 3. `outputs/figuras/curva_roc_test.png` (contrastando el `ROC-AUC = 0.8440` frente al `PR-AUC = 0.2562` para ilustrar el efecto del desbalance).
> 
> 
> 
> 

* **5.2. Desglose por subgrupos operativos (`Type`: `L`, `M`, `H`):**
* *Parámetros a justificar:* Por qué las métricas agregadas ocultan heterogeneidad; análisis de cómo `Type = L` (`n = 1,170`) concentra la mayoría de falsos positivos (`140` FP, `Precision = 0.1250`), mientras `Type = M` (`PR-AUC = 0.4622`) discrimina mejor y `Type = H` tiene muy pocas fallas en prueba (`5` casos), limitando la estabilidad estadística en ese estrato.



> **[INSERTAR TABLA 2: Desempeño en Prueba (`X_test`) por Subgrupo `Type` (`L`, `M`, `H`)]**
> * *Columnas obligatorias:* Subgrupo `Type` | `n` | Fallas reales | `PR-AUC` | `ROC-AUC` | `Recall` | `Precision` | `F1` | `TP / FN / FP`.
> 
> 

---

## 6. Límites, ciclo de vida del modelo y respuesta final

* **6.1. Limitación principal específica (argumentada):**
* *Parámetros a justificar:* Ir más allá de generalidades; vincular concretamente:
1. *Limitación operativa/de modelo:* Alta tasa de falsas alarmas (`Precision = 17.49%` en prueba, es decir, ~`82.5%` de las alertas son falsos positivos) y frontera lineal que no captura interacciones no lineales entre torque, velocidad, temperaturas y desgaste.
2. *Limitación de datos/contexto:* Datos generados bajo una distribución fija sin dimensión temporal real ni historial por equipo.




* **6.2. Qué le pasaría al modelo con el tiempo (Ciclo de vida y monitoreo post-despliegue):**
* *Parámetros a justificar:*
* *Degradación esperada:* Deriva de datos (*data drift* por desgaste de maquinaria, cambios de lote, temperatura ambiente o mantenimiento) y deriva de concepto (*concept drift* en la relación sensores–falla), lo que descalibraría el umbral `0.660` y aumentaría tanto falsos negativos como falsas alarmas.
* *Plan mínimo de vigilancia y mantenimiento:* Monitoreo periódico de distribuciones de entrada (ej. desplazamientos en `Torque` o `Tool wear`), seguimiento de tasa de alertas generadas vs. fallas confirmadas (`Precision` y `Recall` operativos), criterios de recalibración de umbral y cuándo activar un reentrenamiento controlado.




* **6.3. Lo que no se hizo y trabajo futuro:**
* *Parámetros a justificar:* Modelos no lineales (ensambles de árboles / *gradient boosting*) bajo validación cruzada anidada, calibración formal de probabilidades y evaluación temporal real.


* **6.4. Respuesta directa a la pregunta experimental y conclusión:**
* *Parámetros a justificar:* Sí se supera de forma clara y reproducible al *baseline* trivial (`DummyClassifier`: `Recall = 0`, `PR-AUC ≈ 0.0339`), mejorando la detección de fallas, pero con precisión limitada (`17.49%`) y validez acotada descriptivamente al conjunto `AI4I 2020`.



---

## 7. Resumen de reproducibilidad y trazabilidad del repositorio

* *Parámetros a justificar:* Tabla o lista breve con: versión de Python y librerías (`requirements.txt`), semilla global (`SEED = 42`), SHA-256 de `data/ai4i2020.csv`, comando único de ejecución (`python -m src.experimentos`, `python -m src.diagnostico_y_umbral`, `python -m src.evaluacion_final`) y ubicación del registro completo (`outputs/experimentos.jsonl`).

---

# ESTRUCTURA DEL REPOSITORIO REPRODUCIBLE

```text
proyecto-2-mantenimiento-predictivo/
├── README.md                          # Instrucciones exactas de instalación, entorno, comandos y resumen de resultados
├── requirements.txt                   # Versiones fijadas (numpy, pandas, scikit-learn, scipy, matplotlib)
├── .gitignore                         # Ignora __pycache__, entornos virtuales (.venv) y archivos temporales
├── data/
│   └── ai4i2020.csv                   # Dataset original intacto (verificado con SHA-256 en config.py)
├── notebooks/
│   └── 01_exploracion_validacion_datos.ipynb  # Auditoría inicial, distribuciones, calidad de datos y análisis exploratorio
├── src/
│   ├── __init__.py
│   ├── config.py                      # Semillas (SEED=42), rutas, columnas excluidas y función calcular_sha256()
│   ├── pipeline.py                    # IQRWinsorizer sin fuga, ColumnTransformer, DummyClassifier y LogisticRegression
│   ├── experimentos.py                # Partición 80/20 estratificada, StratifiedKFold, comparación pareada y log .jsonl
│   ├── diagnostico_y_umbral.py        # Prueba de permutación, curva de aprendizaje y ajuste de umbral en validación
│   └── evaluacion_final.py            # Evaluación única sobre X_test, desglose por Type y generación de figuras
├── outputs/
│   ├── experimentos.jsonl             # Registro auditado de todas las corridas, configuraciones y métricas por pliegue
│   └── figuras/
│       ├── curva_aprendizaje.png      # Figura 1 del informe
│       ├── matriz_confusion_test.png  # Figura 2a del informe
│       ├── curva_precision_recall_test.png  # Figura 2b del informe
│       └── curva_roc_test.png         # Figura 2c del informe
└── informe/
    └── informe_final.pdf              # Documento final (máx. 5 páginas)

```

### Detalle clave para el `README.md` del repositorio

1. **Propósito y alcance:** Qué pregunta responde el proyecto y sobre qué datos (`AI4I 2020` + su hash SHA-256).
2. **Requisitos e instalación:** `python -m venv .venv` y `pip install -r requirements.txt`.
3. **Orden de ejecución reproducible:**
* Paso 1: `python -m src.experimentos` (validación cruzada y ablación de winsorización).
* Paso 2: `python -m src.diagnostico_y_umbral` (permutación, curva de aprendizaje y selección de umbral).
* Paso 3: `python -m src.evaluacion_final` (evaluación única en prueba y exportación de figuras).


4. **Trazabilidad:** Explicación de cómo leer `outputs/experimentos.jsonl` para verificar cada experimento sin reejecutar.
