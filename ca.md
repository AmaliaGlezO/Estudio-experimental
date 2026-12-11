Read [](file:///d%3A/Escuela/4_Primer%20semestre/IA/Estudio-experimental/Informe.md)

Read [](file:///d%3A/Escuela/4_Primer%20semestre/IA/Estudio-experimental/outputs)

Read [](file:///d%3A/Escuela/4_Primer%20semestre/IA/Estudio-experimental/outputs/figuras)

Read [](file:///d%3A/Escuela/4_Primer%20semestre/IA/Estudio-experimental/notebooks)

Read [](file:///d%3A/Escuela/4_Primer%20semestre/IA/Estudio-experimental/src)

Read changed files in [](file:///d%3A/Escuela/4_Primer%20semestre/IA/Estudio-experimental)

Searched for files matching `**/{requirements.txt,src/__init__.py,.gitignore,informe/**,outputs/figuras/*.png}`, 4 matches

Read [](file:///d%3A/Escuela/4_Primer%20semestre/IA/Estudio-experimental/src/pipeline.py)

Read [](file:///d%3A/Escuela/4_Primer%20semestre/IA/Estudio-experimental/outputs/experimentos.jsonl)

## Estado actual

Ya tienes prácticamente completado el núcleo experimental. Sí están disponibles:

- Datos reales y hash SHA-256.
- Partición 80/20 estratificada.
- Validación cruzada con cinco pliegues.
- Baseline trivial y regresión logística.
- Métricas por pliegue.
- Prueba de permutación.
- Curva de aprendizaje.
- Ajuste de umbral.
- Evaluación final en prueba.
- Matriz de confusión y curvas PR/ROC.
- Análisis por `Type`.
- Registro JSONL.

## Falta para culminar el proyecto

### 1. Selección inconsistente del modelo final

Este punto es crítico:

- Sin winsorización obtuvo PR-AUC `0.4422` en validación.
- Con winsorización obtuvo `0.3258`.
- La comparación pareada indica una diferencia significativa: `-0.1164`, con `p = 0.0038`.

Por tanto, la selección automática no debe quedar en winsorización. El modelo final debería ser `logreg_sin_winsor`, a menos que se justifique otro criterio económico.

También debes congelar:

- Modelo seleccionado.
- Umbral seleccionado.
- Columnas utilizadas.
- Semilla.
- Pipeline utilizado.

### 2. Reentrenar y evaluar sin winsorización

El modelo final actual debería evaluarse nuevamente con:

```text
python -m src.evaluacion
```

pero configurado para `logreg_sin_winsor`. Si el umbral cambia tras la selección final, debe recalcularse únicamente dentro de entrenamiento.

### 3. Generar la figura de curva de aprendizaje

El informe exige:

- `curva_aprendizaje.png`

Tu script calcula la curva y los resultados JSONL, pero no guarda actualmente la figura. Falta implementarla en diagnostico_y_umbral.py.

### 4. Completar el informe final

El archivo Informe.md contiene únicamente la plantilla. Faltan:

- Título y datos personales.
- URL o ruta del repositorio.
- Resultado directo de la pregunta experimental.
- Tabla 1: comparación en validación cruzada.
- Figura 1: curva de aprendizaje.
- Tabla 2: desempeño por `Type`.
- Sección de límites y trabajo futuro.
- Sección de reproducibilidad.
- Respuesta final de máximo cinco páginas.

### 5. Añadir `requirements.txt`

El repositorio no contiene actualmente el archivo de dependencias. Debe incluir las versiones ejecutadas:

- Python `3.11.9`
- NumPy
- Pandas
- Scikit-learn `1.7.0`
- SciPy
- Matplotlib
- Seaborn

Esto es necesario para que otro usuario pueda recrear el entorno.

### 6. Añadir README de instalación

Aunque ya tienes README.md, conviene incluir explícitamente:

- Creación del entorno virtual.
- Instalación con `pip install -r requirements.txt`.
- Comandos de ejecución.
- Ubicación de resultados.
- Explicación de que `Type`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`, `UDI` y `Product ID` están excluidos bajo una razón explícita.

### 7. Revisar nombres de módulos

Para el informe y la reproducibilidad conviene mantener un nombre consistente:

- pipeline.py
- experimentos.py
- diagnostico_y_umbral.py
- evaluacion.py

Los comandos deben coincidir exactamente con los archivos reales.

### 8. Verificar la trazabilidad final

Antes de entregar, evita duplicar resultados antiguos en experimentos.jsonl. Conviene crear una única corrida limpia y registrar:

- Hash final del dataset.
- Fecha de ejecución.
- Versión de Python y scikit-learn.
- Semilla `42`.
- Modelo seleccionado.
- Umbral seleccionado.
- Métricas globales.
- Métricas por `Type`.
- Rutas de las figuras.

## Orden recomendado para finalizar

1. Seleccionar `logreg_sin_winsor` como variante final.
2. Ajustar y congelar su umbral usando solo `X_train`.
3. Guardar las figuras, incluida la curva de aprendizaje.
4. Ejecutar una evaluación final única.
5. Crear `requirements.txt`.
6. Redactar las tablas y figuras del informe.
7. Completar el informe en máximo cinco páginas.
8. Verificar que el README permite reproducir todas las ejecuciones.



Se implementó la comparación con variabilidad:

- Media, desviación estándar, mínimo y máximo.
- Valores individuales por los cinco pliegues.
- Boxplot guardado en comparacion_modelos_pr_auc.png.
- Comparación del baseline, regresión con winsorización y regresión sin winsorización.

Resultados principales:

| Modelo | PR-AUC | ROC-AUC | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| Baseline trivial | `0.0339 ± 0.0003` | `0.5000 ± 0.0000` | `0.0000` | `0.0000` | `0.0000` |
| Logística winsorizada | `0.3372 ± 0.0393` | `0.8107 ± 0.0204` | `0.7345 ± 0.0537` | `0.0962 ± 0.0043` | `0.1701 ± 0.0079` |
| Logística sin winsorizar | `0.4487 ± 0.0266` | `0.8960 ± 0.0190` | `0.7934 ± 0.0900` | `0.1363 ± 0.0093` | `0.2325 ± 0.0174` |

La comparación pareada mostró que sin winsorización tuvo mayor PR-AUC:

- Diferencia: `-0.1114`
- Prueba corregida: `p = 0.0084`
- Intervalo 95%: `[-0.1753, -0.0475]`

Esto confirma que la ventaja no debe interpretarse solamente por promedios. El mejor desempeño interno puede ser optimista porque seleccionó `C`, modelo y umbral usando validación. La prueba final debe evaluar únicamente la configuración ya congelada y describir el potencial descenso como variabilidad muestral o limitación de generalización.

