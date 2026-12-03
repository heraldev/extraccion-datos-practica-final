# Práctica final | Extracción de Datos

Análisis supervisado de tres bases de datos SQLite mediante Python: detección de fraude financiero, clasificación del riesgo de abandono y pronóstico de la clase relativa de consumo eléctrico de la hora siguiente.

## Objetivos

| Caso | Base de datos | Unidad de análisis |
| --- | --- | --- |
| Fintech | `fintech_fraud.db` | Transacción con tarjeta |
| E-commerce | `ecommerce_churn_ltv.db` | Usuario |
| Smart Grid | `smart_grid_energy.db` | Subestación y hora |

Se comparan Regresión Logística, XGBoost y Redes Neuronales. Se aplican ETL, análisis exploratorio, partición de datos, preprocesamiento ajustado en entrenamiento, evaluación y análisis de resultados. PCA se utiliza en E-commerce y Smart Grid.

## Estructura del proyecto

```text
PracticaFinal/
├── data/                         # Bases SQLite originales (locales)
├── fintech/
│   ├── 01_etl.py
│   ├── 02_caracterizacion.py
│   ├── 03_entrenamiento.py
│   └── 04_analisis_resultados.py
├── ecommerce/                    # Los mismos cuatro scripts
├── smart_grid/                   # Los mismos cuatro scripts
├── resultados/                   # Evidencias por caso y fase
├── auditoria_bases.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Requisitos

- Python 3.12 (entorno virtual recomendado).
- NumPy, pandas, matplotlib, seaborn, scikit-learn, XGBoost, PyTorch, joblib y threadpoolctl.
- SQLite está incluido en la biblioteca estándar de Python.
- Espacio libre suficiente para las bases originales, las bases procesadas y los resultados intermedios.

En macOS con Homebrew, XGBoost puede requerir OpenMP:

```bash
brew install libomp
```

Instalación desde la raíz del proyecto con uv:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Si ya existe un entorno virtual compatible, se puede reutilizar. Colocar las tres bases originales en `data/`. No se distribuyen en este repositorio; se requieren las bases entregadas para la práctica.

## Ejecución

Desde la raíz del repositorio:

```bash
python auditoria_bases.py
```

Ejecutar cada caso en orden. Ejemplo para Fintech:

```bash
cd fintech
python 01_etl.py
python 02_caracterizacion.py
OMP_NUM_THREADS=1 python -X faulthandler 03_entrenamiento.py --threads 1
OMP_NUM_THREADS=1 python -X faulthandler 04_analisis_resultados.py
cd ..
```

Repetir la secuencia en `ecommerce/` y `smart_grid/`. Los scripts usan rutas relativas a la estructura del proyecto. Las cuatro fases deben pertenecer a la misma ejecución; el análisis final utiliza predicciones y artefactos guardados durante el entrenamiento. Para regenerar resultados existentes, revisar las opciones de cada script mediante `--help` y conservar una copia de los resultados originales si se desea compararlos.

Las bases procesadas, gráficas, métricas y archivos intermedios se guardan en `resultados/<caso>/<fase>/`. Las evidencias publicadas conservan la numeración original (Fintech 1–20, E-commerce 21–42, Smart Grid 43–66).

## Principales resultados

| Caso | Hallazgo |
| --- | --- |
| Fintech | Ningún umbral alcanza simultáneamente Recall ≥ 80 % y FPR < 1.5 %. La red neuronal obtuvo PR-AUC de 0.2232 en prueba; con ruido adicional, la divergencia comenzó en la época 9. |
| E-commerce | XGBoost obtuvo Macro F1 de 0.8682 en prueba. PCA5 conservó 58.89 % de varianza y redujo el Macro F1. Paid_Search presentó la mayor tasa de falsos negativos de clase 2 entre los canales solicitados. |
| Smart Grid | La red con umbral ajustado logró Recall de 98.25 % en el subconjunto industrial con temperatura media futura superior a 30 °C, pero con FPR de 95.33 %. PC2 mostró una separación débil; no se encontraron diferencias concluyentes por antigüedad. |

## Limitaciones y reproducibilidad

- Fintech: etiquetas observadas con ruido, sin una referencia de fraude limpia; FPR calculado por transacción.
- E-commerce: riesgo observado sin fechas ni seguimiento longitudinal; no demuestra transición futura.
- Smart Grid: clases relativas definidas con percentiles de entrenamiento; no representan sobrecargas físicas ni una predicción continua de demanda. La temperatura futura solo se utiliza para evaluación retrospectiva.
- Las bases, modelos entrenados y archivos individuales de predicción no se publican. Los scripts permiten regenerarlos localmente. Las métricas y gráficas agregadas son evidencia del experimento original; los resultados pueden variar según las versiones de dependencias y el entorno de ejecución.

## Reporte académico

Documento final entregado por separado, con metodología, figuras numeradas, resultados, respuestas a las nueve preguntas analíticas y conclusiones.

**Docente:** M.C.C. Emmanuel Martínez Hernández  
**Asignatura:** Extracción de Datos
