# [Nombre del Repositorio — p. ej., ai4i-fault-prediction-experiments]

Estudio experimental de modelación y evaluación para **[descripción breve del problema, p. ej., la detección temprana de fallas en sistemas de producción a partir de variables operativas y de sensores]**, desarrollado bajo los criterios metodológicos de evaluación y validación experimental (**C7**).

## 1. Formulación del Problema y Alcance

* **Objetivo:** [Explicar qué se busca predecir o clasificar y para qué decisión práctica sirve.]
* **Unidad de análisis:** [Definir qué representa cada fila y qué constituye una instancia/caso nuevo.]
* **Variable objetivo:** [Nombre de la variable target, tipo de tarea y definiciones de clases o valores.]
* **Disponibilidad de información y prevención de fuga (*data leakage*):** [Especificar qué variables están disponibles al momento de la predicción y cuáles deben excluirse.]
* **Alcance del estudio:** Estudio de alcance **específico** sobre **[nombre del dataset / fuente, p. ej., AI4I 2020 Predictive Maintenance Dataset]**; las conclusiones aplican a este dominio y partición experimental, sin extrapolarse automáticamente a otros entornos sin validación adicional.

## 2. Baselines de Referencia

Antes de evaluar modelos más complejos, se establecen líneas base para cuantificar la ganancia real:

1. **Baseline trivial:** `[DummyClassifier / DummyRegressor]` (estrategia mayoritaria, estratificada o media/mediana).
2. **Baseline simple / razonable:** [Modelo interpretable o de baja complejidad, p. ej., Regresión Logística o árbol poco profundo con preprocesamiento mínimo].
3. **Referencia del dominio (si aplica):** [Regla operativa o umbral estándar del problema].

## 3. Diseño Experimental y Validación

* **Principios experimentales:** Aleatorización con semillas fijas explícitas (`SEED = [42]`), replicación en múltiples particiones y control de condiciones entre modelos.
* **Esquema de partición:** [`StratifiedKFold` / `RepeatedStratifiedKFold` / `GroupKFold` / `TimeSeriesSplit`], justificado por [desbalance de clases / agrupación por entidad / orden temporal].
* **Encapsulamiento y validación anidada:** Todo ajuste de imputación, escalado, codificación o selección de características vive dentro de un `Pipeline` por pliegue. Cuando se seleccionan hiperparámetros o candidatos, se emplea validación cruzada anidada para evitar sesgo optimista.
* **Exploración y validación de datos:** Antes del modelado se realizará una auditoría reproducible del conjunto `data/ai4i2020.csv`. Se comprobarán dimensiones, tipos inferidos, nombres de variables, valores ausentes, duplicados exactos e duplicados de identificadores, cardinalidad, valores negativos o fuera de rango, infinitos, inconsistencias categóricas y rangos físicos plausibles. También se documentará la distribución de `Machine failure`, que presenta aproximadamente un 3.39% de fallas, y se visualizarán las distribuciones de las variables operativas mediante histogramas y boxplots.
  * **Detección de valores atípicos:** Se calcularán límites mediante IQR y se compararán, sin eliminar filas de forma automática, las variantes con datos conservados y winsorizados. Los límites IQR se aprenderán únicamente con el conjunto de entrenamiento de cada partición o pliegue; no se usarán estadísticas de prueba ni validación.
  * **Diagnóstico de faltantes:** Se medirán conteos y porcentajes de ausencias por variable y se analizarán asociaciones entre la ausencia, `Machine failure`, `Type` y las variables operativas. Debido a que el CSV real no contiene valores nulos, estos análisis servirán para verificar el mecanismo observado y para definir una estrategia preventiva; no se afirmará MCAR, MAR o MNAR sin evidencia empírica.
  * **Tratamiento preventivo:** Los datos numéricos se imputarán mediante mediana y se añadirán indicadores de ausencia; las categorías ausentes se representarán con `Missing` y `Type` se codificará mediante one-hot encoding. Todos los ajustes estarán dentro de un `Pipeline` y `ColumnTransformer`, ajustándose solo con los datos de entrenamiento.
  * **Consistencia física y ruido:** Se comprobarán relaciones básicas, como temperaturas negativas o proceso inferior al aire, velocidad o torque negativos y desgaste negativo. Los valores atípicos se mantendrán si representan condiciones operativas plausibles y pueden ser señales de falla; solo se corregirán o excluirán los casos con una inconsistencia demostrable.
  * **Prevención de fuga:** Antes de dividir los datos se excluirán `UDI` y `Product ID` como identificadores, junto con `TWF`, `HDF`, `PWF`, `OSF` y `RNF` por revelar directamente los modos de falla asociados con `Machine failure`.
  * **Entregables de exploración:** El notebook `notebooks/01_exploracion_validacion_datos.ipynb` conserva tablas de calidad por variable, porcentajes de clase, conteo de atípicos, gráficos de distribución y registros de las decisiones tomadas. Los hallazgos se separarán entre hechos observados y hipótesis.

## 4. Métricas, Umbral y Comparación Estadística

* **Métrica principal y costo de error:** [Definir la métrica principal — p. ej., F1, PR-AUC, recall o costo esperado — y explicar el trade-off entre falsos negativos y falsos positivos en el dominio.]
* **Ajuste de umbral:** [Indicar si se optimiza el umbral de decisión en validación y bajo qué criterio.]
* **Métricas complementarias y subgrupos:** [Reportar métricas secundarias, matriz de confusión y desempeño desagregado por subgrupos relevantes.]
* **Pruebas estadísticas pareadas:** Comparación de modelos sobre los mismos pliegues mediante la prueba $t$ corregida de Nadeau y Bengio (junto con intervalos de confianza) y control de comparaciones múltiples (Holm / Bonferroni).

## 5. Estudio de Ablación y Selección Final

* **Estudio de ablación:** Retiro o sustitución sistemática de un componente a la vez ([grupos de variables, pasos de preprocesamiento o transformaciones]), reentrenando bajo el mismo protocolo para medir la caída marginal y su variabilidad.
* **Criterios de selección del modelo final:** Decisión multicriterio balanceando rendimiento estadístico, parsimonia (p. ej., regla de un error estándar), costo computacional, interpretabilidad y mantenibilidad.

## 6. Estructura del Repositorio

```text
.
├── data/                  # Datos de entrada (o instrucciones/scripts para obtenerlos)
├── notebooks/             # Exploración, validación de datos y análisis de resultados
├── src/                   # Código modular: preprocesamiento, modelos, evaluación y ablación
├── outputs/
│   ├── experimentos.jsonl # Registro de corridas, métricas, configuraciones y pruebas fallidas
│   └── figuras/           # Curvas de aprendizaje, matrices de confusión y gráficos de ablación
├── requirements.txt       # Dependencias y versiones fijadas
└── README.md
```