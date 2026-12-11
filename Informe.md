# Informe Final — Predicción experimental de fallas industriales con AI4I 2020

**Autor/a:** AmaliaGlezO  
**Asignatura:** Inteligencia Artificial — Proyecto 2  
**Fecha:** 11 de diciembre de 2026  
**Repositorio:** Estudio-experimental  
**Dataset y trazabilidad:** `data/ai4i2020.csv`; SHA-256 `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`

## 1. Problema, pregunta experimental y alcance

Cada registro del conjunto AI4I 2020 describe las condiciones operativas de una máquina y contiene una etiqueta binaria `Machine failure`. Se utiliza como unidad de análisis una observación individual: `0` indica ausencia de falla y `1`, presencia de falla. Los predictores seleccionados son `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]` y `Tool wear [min]`.

**Pregunta experimental:** ¿Puede un modelo de clasificación superar a una estrategia trivial al detectar máquinas que presenten `Machine failure = 1`, utilizando `Type` y las variables operativas?

Se excluyeron `UDI` y `Product ID` por ser identificadores; `TWF`, `HDF`, `PWF`, `OSF` y `RNF` también se excluyeron porque representan modos específicos de falla asociados al resultado y provocarían fuga de información. El análisis se limita a una clasificación predictiva dentro de la distribución representada por AI4I 2020. No se demuestra causalidad ni se garantiza generalización automática a otras plantas o máquinas.

## 2. Datos, calidad y prevención de fuga

El conjunto contiene 10,000 filas y 14 columnas. Hay 9,661 casos normales y 339 fallas, por lo que la clase positiva representa el 3.39% del conjunto. No se observaron valores nulos ni duplicados exactos. Las variables tienen tipos coherentes y se verificaron rangos físicos básicos, espacios categóricos e infinitos. Como no existen valores ausentes reales, no se pudo clasificar empíricamente el mecanismo MCAR, MAR o MNAR; la imputación se implementó como estrategia preventiva dentro del pipeline.

Antes del modelado se realizó una partición estratificada de 80%/20%: 8,000 registros para entrenamiento y 2,000 reservados para prueba. Se conservaron 68 fallas en prueba. La semilla fue `SEED = 42` y la validación interna fue `StratifiedKFold(n_splits=5, shuffle=True)`. Todos los ajustes se realizaron dentro de cada partición de entrenamiento:

- mediana e indicador de ausencia para variables numéricas;
- categoría `Missing` y one-hot encoding para `Type`;
- winsorización IQR como variante comparada, calculada por pliegue;
- `RobustScaler` para reducir la influencia de la escala de las variables.

El conjunto de prueba no intervino en la selección de columnas, imputadores, codificadores, escaladores, límites IQR, regularización, modelo o umbral.

## 3. Diseño experimental y selección

Como referencia trivial se utilizó `DummyClassifier(strategy="most_frequent")`. Siempre predice ausencia de falla y cuantifica el piso mínimo que no aprende patrones. Como baseline aprendible se empleó regresión logística con `class_weight="balanced"`, `max_iter=1000` y semilla 42. Se compararon variantes con y sin winsorización IQR sobre los mismos cinco pliegues.

La métrica principal fue PR-AUC, apropiada para una clase positiva minoritaria. Se reportaron ROC-AUC, recall, precisión y F1 como métricas complementarias. Accuracy no se utilizó como criterio principal porque un modelo trivial alcanzaría aproximadamente 96.61% sin detectar ninguna falla.

La regularización `C` se eligió mediante `GridSearchCV` con `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` sobre los 8,000 registros de entrenamiento, antes de ver `X_test`. Para cada candidato se calculó PR-AUC en los cinco pliegues; `C=0.1` obtuvo la mayor media (`0.4487`) y fue utilizado en el modelo final.

El umbral se ajustó dentro del mismo conjunto de entrenamiento mediante validación estratificada. Para cada pliegue externo se calcularon las predicciones fuera de muestra y el costo de clasificación como `20 × FN + 1 × FP`. El umbral `0.500` obtuvo costo medio por pliegue `495.8`, mientras que el umbral optimizado `0.650` obtuvo `490.6`, una reducción promedio de `5.2` unidades por pliegue. También cambió el recall de `0.7934` a `0.7453`, la precisión de `0.1363` a `0.1600` y el F1 de `0.2325` a `0.2628`. La disminución del recall se considera aceptable si el costo relativo asigna mayor importancia a reducir el tipo de error representado por un falso negativo. La configuración final fue congelada antes de consultar el conjunto de prueba.

| Modelo | PR-AUC | ROC-AUC | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| DummyClassifier | 0.0339 ± 0.0003; [0.0338, 0.0344] | 0.5000 ± 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Regresión con winsorización | 0.3372 ± 0.0393; [0.2926, 0.3802] | 0.8107 ± 0.0204 | 0.7345 ± 0.0537 | 0.0962 ± 0.0043 | 0.1701 ± 0.0079 |
| Regresión sin winsorización | 0.4487 ± 0.0266; [0.4153, 0.4853] | 0.8960 ± 0.0190 | 0.7934 ± 0.0900 | 0.1363 ± 0.0093 | 0.2325 ± 0.0174 |

*Tabla 1. Comparación en validación cruzada estratificada de cinco pliegues. Se presenta media ± desviación estándar; PR-AUC también incluye mínimo y máximo.*

**Comparación de variabilidad entre modelos**

![Comparación de PR-AUC por modelo](outputs/figuras/comparacion_modelos_pr_auc.png)

La comparación pareada de winsorización indicó diferencia media de PR-AUC de `-0.1114` a favor de la variante sin winsorización. Esta diferencia es coherente con el significado físico de varias variables. En mantenimiento predictivo, valores elevados de torque o velocidad rotacional y acumulación de desgaste pueden representar sobrecarga o aproximación a una condición crítica, no necesariamente errores de medición. Al recortar estos extremos mediante IQR, la variante winsorizada reduce parte de la separación asociada a esos estados y disminuye la capacidad de la regresión lineal para distinguir fallas; conservar los valores permite que los coeficientes aprendan la asociación entre niveles extremos y `Machine failure`. No se eliminan los extremos del conjunto: los resultados sugieren que, en este dominio, deben interpretarse como señales potenciales y no como ruido automático.

## 4. Diagnósticos y ajuste dentro de validación

La prueba de permutación arrojó PR-AUC real `0.4487`, frente a una distribución nula máxima `0.0522` y media `0.0377`, con `p = 0.0099`. Esto indica que el modelo aprende señal por encima del azar con alta confianza estadística.

La curva de aprendizaje mostró PR-AUC de validación creciente desde `0.3946` en 960 observaciones hasta `0.4487` en 6,400. Entrenamiento y validación convergen aproximadamente alrededor de `0.45`, con una brecha pequeña al mayor tamaño. El patrón sugiere limitada ganancia adicional por simples cambios de tamaño y una posible limitación de frontera lineal, más que sobreajuste severo.

**Figura 1. Curva de aprendizaje PR-AUC**

![Curva de aprendizaje PR-AUC](outputs/figuras/curva_aprendizaje.png)

La curva muestra convergencia moderada entre entrenamiento y validación.

En validación, el umbral `0.500` obtuvo recall `0.7934`, precisión `0.1363`, F1 `0.2325` y costo medio por pliegue `495.8`. El umbral optimizado `0.650` obtuvo recall `0.7453`, precisión `0.1600`, F1 `0.2628` y costo medio `490.6`. Aunque disminuye el recall, mejora el equilibrio entre precisión y costo. La configuración final fue congelada antes de consultar el conjunto de prueba.

## 5. Evaluación final en prueba y subgrupos

Se realizó una evaluación única sobre las 2,000 observaciones reservadas. El modelo final fue `logreg_sin_winsor`, con `C = 0.1` y umbral `0.650`. Los resultados fueron:

- PR-AUC: `0.3828`.
- ROC-AUC: `0.9061`.
- Recall: `0.7500`.
- Precision: `0.2277`.
- F1: `0.3493`.
- Costo operacional: `513.0`.
- Matriz de confusión: TN `1,759`, FP `173`, FN `17`, TP `51`.

El modelo detectó 51 de las 68 fallas reales y dejó 17 fallas sin detectar. Sin embargo, 173 de las 224 alertas positivas fueron falsas. Por ello, el desempeño mejora sustancialmente al baseline, pero no puede considerarse de alta precisión.

| Type | n | Fallas reales | PR-AUC | ROC-AUC | Recall | Precision | F1 | TP / FN / FP |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| H | 214 | 5 | 0.5230 | 0.9627 | 0.8000 | 0.2222 | 0.3478 | 4 / 1 / 14 |
| L | 1,170 | 38 | 0.3109 | 0.8946 | 0.7368 | 0.1830 | 0.2932 | 28 / 10 / 125 |
| M | 616 | 25 | 0.5816 | 0.9143 | 0.7600 | 0.3585 | 0.4872 | 19 / 6 / 34 |

*Tabla 2. Desempeño por subgrupo `Type` en prueba.*

Las métricas agregadas ocultan heterogeneidad. El subgrupo `M` obtuvo la mejor PR-AUC y precisión, mientras que `L` concentró la mayor cantidad de falsas alarmas. El subgrupo `H` contiene solamente cinco fallas reales, por lo que sus resultados tienen mayor incertidumbre.

**Figura 2. Evaluación final en prueba**

**Matriz de confusión**

![Matriz de confusión](outputs/figuras/matriz_confusion_test.png)

**Curva Precision-Recall**

![Curva Precision-Recall](outputs/figuras/curva_precision_recall_test.png)

**Curva ROC**

![Curva ROC](outputs/figuras/curva_roc_test.png)

## 6. Límites, ciclo de vida y conclusión

La limitación principal es operativa: la precisión final fue 22.77%, por lo que cerca del 77.23% de las alertas fueron falsas alarmas. Esto podría generar fatiga de alarmas y revisiones innecesarias, especialmente en `Type=L`. Además, la regresión logística puede no representar interacciones no lineales complejas entre torque, velocidad, temperaturas y desgaste.

AI4I 2020 no contiene dimensión temporal real ni historial longitudinal identificado por máquina. Por ello, no se ha demostrado seguimiento continuo ni extrapolación a otras plantas. Con el tiempo podrían aparecer data drift y concept drift debido a cambios de mantenimiento, lote, temperatura, desgaste o proceso. Los pesos lineales y el umbral `0.650` podrían descalibrarse y aumentar tanto las falsas alarmas como las fallas no detectadas.

Tras el despliegue conviene vigilar distribuciones de entrada, tasa real de fallas, alertas emitidas, precision, recall, F1, PR-AUC y costo por subgrupo. La recalibración del umbral debe basarse en datos recientes y confirmados. El reentrenamiento se justificaría ante deriva persistente, caída sostenida de métricas o cambios importantes del proceso. No debe ajustarse el umbral de forma repetida sobre el mismo conjunto de operación hasta lograr el resultado deseado.

Como trabajo futuro se recomienda probar árboles o ensambles bajo validación cruzada anidada, calibrar probabilidades y realizar una evaluación temporal con historial por máquina. También sería útil incorporar datos de mantenimiento y condiciones ambientales.

## 7. Conclusión y trazabilidad

Sí se responde afirmativamente a la pregunta experimental: la regresión logística supera al `DummyClassifier`, cuya recall fue 0 y cuya PR-AUC fue aproximadamente 0.0339. El modelo final logró detectar 75% de las fallas en prueba y mejoró claramente el ranking y la discriminación. No obstante, su baja precisión limita su uso operativo directo.

La semilla global fue 42, la partición fue estratificada 80/20 y la validación fue estratificada con cinco pliegues. Las configuraciones, métricas por pliegue y resultados de prueba están registrados en `outputs/experimentos.jsonl`. Las figuras están en `outputs/figuras/`; el pipeline, la configuración y los scripts se encuentran en `src/`. El estudio describe el comportamiento predictivo de AI4I 2020 bajo el protocolo aplicado, sin atribuir causalidad ni asegurar generalización automática.
