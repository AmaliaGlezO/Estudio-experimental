# Revisión crítica por pares — Informe 3 (`AI4I 2020 Predictive Maintenance Dataset`)

## 1. Síntesis del informe revisado y aciertos iniciales

El **Informe 3** (*Predicciones de fallas en sistemas de producción*) aborda la predicción de fallas industriales sobre el conjunto `AI4I 2020` (`10,000` filas, `14` columnas) mediante *Bosques Aleatorios* (`MultiOutputClassifier` con `class_weight="balanced"`) y un *Perceptrón Multicapa* (`MLP` secuencial con capas densas de 128 y 64 neuronas con ReLU, dropout `0.2` y salida sigmoide de 5 neuronas para los modos de falla).

Como aciertos, el informe identifica el desbalance de clases (~`3.4%` de fallos, `339` casos frente a `9,661` normales en la Figura 1), describe los modos específicos (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) y las variantes `L/M/H`, examina la distribución de fallos según el tipo de producto (Figura 3) y reporta métricas desglosadas por clase junto con matrices de confusión.

---

## 2. Valoración crítica según los criterios de la C7

* **Pregunta, unidad de análisis y alcance:** El informe plantea predecir fallos antes de que ocurran, pero cambia el foco operativo entre el texto y el modelado: habla de predecir fallas en general y de variables operativas (`Temperatura del aire [K]`, `Temperatura del proceso [K]`, `Velocidad de rotación [RPM]`, `Par [Nm]`, `Desgaste de la herramienta [min]` y `Type`), pero entrena modelos multietiqueta para las 5 columnas de fallos (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) sin aclarar cómo se relacionan con la predicción anticipada o cómo se trata la coincidencia entre modos. Tampoco delimita si su conclusión aplica solo al conjunto `AI4I 2020` ni discute la ausencia de agrupamiento por máquina o secuencia temporal.


* *Corrección:* Formular una pregunta concreta con unidad de análisis, variable objetivo y alcance explícito, y excluir columnas posteriores al evento o derivadas de la etiqueta si el objetivo es anticipar fallas.




* **Ausencia de *baseline* y prueba de no-trivialidad:** No incluye un *baseline* trivial (como `DummyClassifier` prediciendo la clase mayoritaria) ni una referencia simple e interpretable (como regresión logística). Sin referencia, no queda claro cuánto aporta un `MLP` o un bosque aleatorio frente a una regla trivial en un problema donde ~`96.6%` de las observaciones no presentan falla.


* *Corrección:* Incorporar al menos `DummyClassifier` y un modelo lineal/simple dentro del mismo protocolo de evaluación.




* **Métricas y costo del error:** El informe destaca `binary_accuracy` de `0.9972` en entrenamiento y `0.9954–0.9957` en validación para el `MLP` (Figuras 4 y 5), y reporta `F1-score` micro de `0.60` y `0.62` (Cuadros 1 y 2). En un conjunto con ~`3.4%` de fallos, la exactitud es engañosamente alta porque dominar la clase mayoritaria ya da valores elevados sin detectar fallos, y la C7 advierte que la métrica debe justificarse por el costo relativo de falsos negativos (no detectar un fallo) frente a falsos positivos (intervenciones innecesarias). Además, se fija un umbral `0.5` en la sigmoide del `MLP` sin justificarlo por costos ni calibrarlo en validación.


* *Corrección:* Elegir una métrica principal acorde al desbalance y al costo de los errores (como `PR-AUC` y métricas centradas en la clase positiva/costo esperado), reportar matrices de confusión y seleccionar o analizar el umbral sobre validación, no sobre prueba.




* **Partición, fuga de datos y replicabilidad:** El informe indica que los datos se dividen en entrenamiento y prueba, y el entrenamiento en validación, y que se aplica `StandardScaler` y mapeo de `Type`, pero no detalla semillas (`random_state`), esquemas estratificados ni si el escalado y demás ajustes se encapsulan dentro de cada pliegue/partición. Tampoco reporta variabilidad entre semillas o pliegues (media ± desviación estándar) ni pruebas pareadas o estudios de ablación.


* *Corrección:* Usar partición estratificada con semillas declaradas, encapsular todo preprocesamiento dentro de `Pipeline` / validación cruzada, reportar dispersión entre repeticiones o pliegues y registrar configuraciones y resultados para asegurar reproducibilidad.




* **Diagnóstico de clases minoritarias y sobreajuste:** Tanto en *Bosques Aleatorios* (Cuadro 1) como en el otro clasificador reportado (Cuadro 2), `TWF` (soporte `14`) y `RNF` (soporte `6`) obtienen `0.00` en `Precision`, `Recall` y `F1-Score`, y en el `MLP` el `F1` cae de ~`0.79–0.80` en entrenamiento (Figura 4) a ~`0.64–0.68` en validación (Figura 5). Esto evidencia dificultad para generalizar en fallos poco frecuentes y posible brecha entre entrenamiento y validación.


* *Corrección:* Analizar el desbalance por clase, revisar curvas de aprendizaje o diagnóstico de sesgo/varianza y evitar presentar métricas aisladas sin discutir las limitaciones de muestra en las clases raras.





---

## 3. Conclusión de la revisión

El **Informe 3** ofrece una descripción exploratoria útil de `AI4I 2020`, pero sus conclusiones sobre el desempeño de los modelos resultan insuficientemente respaldadas bajo los criterios de la **C7** por apoyarse en exactitud alta en datos desbalanceados, carecer de *baselines* formales, omitir detalles de partición/semillas/dispersión y no vincular métricas ni umbrales con el costo de los errores.

