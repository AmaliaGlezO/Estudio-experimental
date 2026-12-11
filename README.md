# Proyecto 2 — Predicción experimental de fallas industriales

Estudio experimental de modelación y evaluación para la detección de fallas en maquinaria a partir de variables operativas y del tipo de producto. El proyecto se desarrolla con la base `AI4I 2020 Predictive Maintenance Dataset`, disponible en `data/ai4i2020.csv`, y sigue los criterios metodológicos de diseño experimental establecidos en la conferencia C7.

## 1. Pregunta experimental

**Problema:** Estimar si una máquina presentará una falla a partir de variables disponibles antes de que la falla sea conocida.

**Pregunta concreta:** ¿Puede un modelo de clasificación superar la precisión de una estrategia trivial al detectar máquinas que presentarán la clase `Machine failure = 1`, utilizando el tipo de producto y variables operativas como temperatura, velocidad, torque y desgaste?

* **Unidad de análisis:** cada fila representa una observación individual de operación de una máquina.
* **Tarea:** clasificación binaria.
* **Variable objetivo:** `Machine failure`, donde `0` indica ausencia de falla y `1` indica presencia de falla.
* **Población y alcance:** los resultados son válidos para la distribución representada por el conjunto AI4I 2020. No se puede afirmar causalidad ni extrapolar automáticamente a cualquier máquina o proceso industrial real sin nuevos datos y validación.
* **Variables predictoras iniciales:** `Type`, temperatura del aire, temperatura del proceso, velocidad rotacional, torque y desgaste de herramienta.

### Prevención de fuga de datos

Antes de dividir y ajustar los modelos se excluirán:

* `UDI` y `Product ID`: identificadores o columnas potenciales de memorización sin valor operativo generalizable.
* `TWF`, `HDF`, `PWF`, `OSF` y `RNF`: son modos específicos de falla asociados directamente con el resultado. Utilizarlos introduciría fuga de información, porque en el conjunto indican o representan información posterior al evento que se intenta predecir.

## 2. Baseline

Se utilizarán dos referencias:

1. **Baseline trivial:** `DummyClassifier(strategy="most_frequent")`.

   * Siempre predice la clase mayoritaria.
   * Es adecuado porque cuantifica el desempeño mínimo que obtendría un modelo que no aprende patrones.
   * Permite demostrar si un modelo real aporta valor frente a simplemente predecir que no ocurrirá una falla.

2. **Baseline simple:** regresión logística con escalado robusto y preprocesamiento dentro de un `Pipeline`.

   * Es interpretable y presenta baja complejidad.
   * Permite comparar una estrategia aprendida con el piso trivial.
   * Puede configurarse con `class_weight="balanced"` para dar mayor importancia a la clase minoritaria durante el entrenamiento.

La inclusión de ambos baselines separa el piso trivial de un modelo lineal razonable y evita confundir la ausencia de aprendizaje con una mejora predictiva real.

## 3. Esquema de partición

Se utilizará una partición reproducible:

* Semilla fija: `SEED = 42`.
* 80% entrenamiento y 20% prueba mediante `train_test_split` estratificado.
* Validación cruzada estratificada con cinco pliegues sobre el conjunto de entrenamiento.
* Opcionalmente, varias semillas de partición en análisis de sensibilidad.

La estratificación es apropiada porque aproximadamente el 3.39% de las observaciones corresponde a fallas y el resto no. Una partición aleatoria sin estratificar podría dejar poca representación de la clase positiva en algún conjunto.

No se conoce una estructura temporal ni un identificador explícito de máquina física que permita una partición por tiempo o por entidad. Por ello, `StratifiedKFold` es el esquema apropiado para los datos disponibles. Si se incorpora después una variable de máquina o de tiempo, deberá reconsiderse el uso de `GroupKFold` o `TimeSeriesSplit`.

### Prevención de fuga dentro de la partición

El conjunto de prueba permanecerá reservado hasta una evaluación final. Todos los ajustes se realizarán dentro de los pliegues de validación:

* Imputación por mediana para variables numéricas.
* Indicadores binarios de ausencia.
* Codificación one-hot de `Type`.
* Winsorización IQR antes del escalado y robusta frente a extremos.
* `RobustScaler` después de la winsorización.
* Codificación e imputación ajustadas únicamente con el entrenamiento de cada pliegue.

No se utilizarán estadísticas del conjunto de prueba para calcular límites IQR, medianas, escalas ni categorías. Si se ajustan hiperparámetros o el umbral, se utilizará validación interna; no se optimizarán directamente sobre el conjunto de prueba.

## 4. Métricas

La métrica principal será **PR-AUC**. Se utilizarán como métricas complementarias:

* Recall de la clase positiva.
* Precision de la clase positiva.
* F1.
* ROC-AUC.
* Matriz de confusión.
* Curvas Precision-Recall y ROC.

Se conservará también el recall y el F1 por pliegue para reportar media y desviación estándar. En el análisis de estabilidad se compararán varias particiones o semillas y se informará la variabilidad.

### Umbral de decisión

El umbral inicial será 0.5. Como umbral alternativo se podrá seleccionar una configuración dentro de la validación que cumpla un criterio predefinido. Por ejemplo:

* Maximizar F1 sujeto a un recall mínimo, si el objetivo operacional requiere detectar al menos el 70% de las fallas.
* Minimizar falsos negativos cuando el costo de no detectar una falla sea mayor que el costo de una inspección adicional.

El criterio exacto deberá fijarse antes de evaluar el conjunto de prueba. La selección del umbral no debe basarse en ajustar repetidamente el 20% reservado para prueba.

## 5. Justificación

La métrica principal no será accuracy. Con aproximadamente el 96.61% de registros normales, un modelo podría alcanzar una exactitud alta y aun así no detectar fallas.

PR-AUC es apropiada porque mide la capacidad de distinguir fallas en una distribución fuertemente desbalanceada. El recall cuantifica cuántas fallas reales se detectan, mientras que la precisión indica cuántas alarmas positivas son realmente fallas. F1 resume el equilibrio entre ambas medidas.

ROC-AUC se reportará como métrica complementaria, aunque puede parecer optimista en presencia de desbalance porque considera correctamente también las muchas observaciones negativas. La matriz de confusión permite interpretar directamente los costos de falsos negativos y falsos positivos.

La validación estratificada es apropiada por el desbalance de la variable objetivo y mantiene una proporción representativa de fallas en cada pliegue. La partición fija permite comparar modelos bajo las mismas condiciones; las repeticiones con varias semillas permiten evaluar si los resultados dependen de una partición favorable.

El pipeline evita que la imputación, winsorización, escalado y codificación aprendan información de prueba o validación. Este diseño reduce el sesgo optimista y permite una comparación justa entre el baseline trivial, la regresión logística y otros modelos posteriores.

## 6. Estrategia de selección y estabilidad

El modelo se seleccionará según criterios establecidos antes de mirar el conjunto de prueba:

* Mayor PR-AUC media en validación cruzada.
* Recall mínimo compatible con el objetivo del proyecto.
* Diferencia limitada frente al F1 y la estabilidad entre pliegues.
* Parsimonia y capacidad de interpretación.

Los resultados se reportarán como media ± desviación estándar en validación y como única evaluación final en prueba. No se interpretarán los coeficientes como relaciones causales.

Se conservarán también Recall y F1 por pliegue. Para cada modelo se reportarán media, desviación estándar, mínimo y máximo de PR-AUC, ROC-AUC, Recall, Precision y F1. La comparación se realizará mediante boxplots y tablas sobre las mismas particiones estratificadas.

La selección de modelos, hiperparámetros y umbrales puede optimizarse en validación. Ese rendimiento puede ser optimista respecto al conjunto externo porque la configuración se ajustó a los datos de entrenamiento y validación. El conjunto de prueba solo evalúa una vez la configuración ya congelada. Ambos resultados se interpretan conjuntamente y con su variabilidad: la validación estima estabilidad interna; la prueba estima transferencia a casos nuevos dentro del alcance del estudio.

## 7. Exploración y validación de datos

El notebook `notebooks/01_exploracion_validacion_datos.ipynb` contiene la auditoría previa al modelado:

* Trazabilidad del archivo mediante SHA-256.
* Dimensiones, tipos inferidos y nombres de variables.
* Conteo y proporción de valores nulos.
* Valores duplicados exactos y duplicados de identificadores.
* Cardinalidad y categorías inconsistentes.
* Infinitos, negativos y valores fuera de rangos físicos plausibles.
* Distribución de `Machine failure` y variables operativas.
* Histogramas y boxplots.
* Conteo de atípicos mediante IQR.
* Comparación entre conservar atípicos y aplicar winsorización.
* Consistencia entre temperaturas, velocidad, torque y desgaste.
* Exclusión documentada de identificadores y columnas relacionadas directamente con la etiqueta.

Debido a que el CSV real no contiene valores nulos observables, no se afirmará que existe un mecanismo MCAR, MAR o MNAR sin evidencia adicional. Se implementará una estrategia preventiva dentro del pipeline para que el experimento pueda manejar ausencias si aparecen en datos futuros.

Los atípicos se conservarán cuando representen condiciones físicas plausibles y puedan ser señales de falla. Solo se corregirán o eliminarán registros con inconsistencias demostrables. Los límites IQR se aprenderán exclusivamente con los datos de entrenamiento de cada partición o pliegue.

## 8. Entregables experimentales

El repositorio debe registrar:

* Configuración de particiones y semillas.
* Pipeline completo de preprocesamiento.
* Métricas por pliegue y resultados agregados.
* Resultados del baseline y del modelo principal.
* Umbral seleccionado y justificación operacional.
* Matriz de confusión y curvas de evaluación.
* Estudio de sensibilidad a atípicos y semillas.
* Resultado final único sobre el conjunto de prueba.

## 9. Límites concretos y ciclo de vida del modelo

### Limitaciones específicas

La limitación operativa principal es la baja precisión del modelo: con el modelo final `logreg_sin_winsor`, el umbral congelado `0.650` y el conjunto de prueba obtuvo precisión `0.2277`. Esto significa que 173 de las 224 alertas positivas fueron falsas alarmas. El exceso de falsas alarmas puede producir fatiga de alarmas, revisiones innecesarias y pérdida de confianza en el sistema. El efecto no fue uniforme: `Type = L` obtuvo precisión `0.1830` y produjo 125 falsos positivos, frente a `0.3585` en `Type = M` y `0.2222` en `Type = H`.

También existe una limitación de contexto y evaluación. AI4I 2020 no contiene una dimensión temporal real ni un historial longitudinal identificado por máquina. Por ello, no se ha demostrado desempeño bajo seguimiento continuo, degradación progresiva, mantenimiento, cambios de lote ni operación en otras plantas o tipos de equipo.

### Qué ocurriría con el tiempo

Sin una vigilancia posterior, la distribución de las variables podría alejarse de la utilizada durante el entrenamiento. Cambios en temperatura ambiente, velocidades, torque, desgaste de herramienta, procesos de mantenimiento o proporción de fallas pueden producir *data drift*. Además, puede cambiar la relación entre sensores y fallas debido a modificaciones de maquinaria o procedimientos, generando *concept drift*.

En ambos escenarios pueden reducirse el recall y la precisión. Los pesos lineales y el umbral `0.650`, optimizado con costo relativo `FN=20` y `FP=1`, podrían quedar descalibrados: un desplazamiento puede aumentar falsas alarmas o, si el modelo se vuelve conservador, aumentar fallas no detectadas.

### Vigilancia y mantenimiento

Después del despliegue conviene monitorear:

* Desplazamientos en las distribuciones de `Type`, temperatura del aire, temperatura del proceso, velocidad, torque y desgaste.
* Tasa de alertas emitidas y proporción de fallas confirmadas.
* Evolución real de Precision, Recall, F1, PR-AUC y costo operativo.
* Diferencias entre `Type = L`, `M` y `H`.
* Número de fallas no detectadas y tiempo entre alerta y diagnóstico.

La recalibración del umbral debe justificarse con datos recientes y confirmados, sin usar fallas futuras ni evaluar el umbral repetidamente sobre el mismo conjunto de despliegue hasta alcanzar un resultado deseado. El reentrenamiento controlado deberá activarse ante deriva significativa de entrada, caída sostenida de métricas operativas o cambios del proceso. Antes de desplegar una nueva versión conviene usar una partición temporal o nueva validación externa, no modificar el modelo basándose solo en el conjunto de prueba ya observado.

No se ha demostrado seguimiento temporal continuo, extrapolación a otras plantas ni causalidad entre variables operativas y fallas. El modelo ofrece una estimación predictiva limitada al dominio representado por AI4I 2020.

## 10. Conclusión metodológica

El diseño permite medir si existe una mejora real respecto al baseline y reduce el riesgo de fuga de datos, sesgo optimista y sobreajuste a una sola partición. Las conclusiones se limitarán al conjunto AI4I 2020 y el esquema experimental definido, sin interpretación causal ni generalización automática a otros entornos industriales.

## 11. Estructura del Repositorio

```text
.
├── data/                  # Datos de entrada
├── notebooks/             # Exploración y validación de datos
├── src/                   # Código modular y modelado
├── outputs/               # Métricas, registros y figuras
├── requirements.txt       # Dependencias
└── README.md
```