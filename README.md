<div style="text-align: center;">

# Actividad 4 | Métricas de calidad de resultados

### Big Data con PySpark — medición de la calidad de modelos de ML

**Tecnológico de Monterrey** · Maestría en Inteligencia Artificial Aplicada
**TC4034 — Análisis de Grandes Volúmenes de Datos**

**Alumno:** Oscar Alberto Ramírez Anaya · **Matrícula:** A01795438 · **Correo:** A01795438@tec.mx
**Modalidad:** Individual · **Fecha:** Junio 2026

</div>

---

## Descripción

Este repositorio profundiza en la **medición de la calidad** de modelos de aprendizaje automático sobre
**grandes volúmenes de datos** con **PySpark (MLlib)**. Se retoma la base global
**D = NYC TLC Yellow Taxi 2024**, las **variables de caracterización** (`tipo_dia × zona_origen ×
tipo_pago` → 12 estratos) y la **estrategia de muestreo estratificado** desarrolladas en la actividad
previa, y sobre esa base se construye la muestra **M**, se hace la partición train/test, se **seleccionan
y argumentan las métricas** apropiadas, se **ajustan hiperparámetros** con validación cruzada y se
**analizan** los resultados.

El entregable es un único notebook ejecutado con outputs y gráficos:

| Notebook | Escala | Cómputo | Salidas |
|---|---|---|---|
| **`Metricas_A01795438.ipynb`** | 3 meses (~9.5M) → M ≈ 50k | PySpark **local** (`local[*]`) | **Ejecutado, con gráficos** |

> El mismo pipeline escala sin cambios a **GCP Dataproc** (12 meses, ~41M registros) leyendo desde Cloud
> Storage, como se demostró en la actividad anterior.

## El notebook — descargar o visualizar

- **Visualizar en GitHub:** [`Metricas_A01795438.ipynb`](./Metricas_A01795438.ipynb)
- **Visor enriquecido (nbviewer):** https://nbviewer.org/github/oscar-ramirez-anaya/metrica_calidad_resultados/blob/main/Metricas_A01795438.ipynb
- **Descargar (raw):** https://raw.githubusercontent.com/oscar-ramirez-anaya/metrica_calidad_resultados/main/Metricas_A01795438.ipynb

## Las cinco secciones del notebook

1. **Construcción de la muestra M** — muestreo estratificado **proporcional**; dimensionamiento de cada
   `M_i` (`n_i = P_i·n`) argumentando por qué la asignación proporcional **no inyecta sesgo**.
2. **Construcción Train – Test** — partición **estratificada por estrato** (70/30), con verificación de
   `Tr_i ∩ Ts_i = ∅`, `∪ = M` y preservación de la proporción de clases. Control de **fuga de datos**.
3. **Selección de métricas para medir calidad de resultados** — catálogo **argumentado** para *big data*
   y desbalance: supervisado (Precisión, Recall, Especificidad, F1, Balanced Acc, **MCC**, **AUC-ROC**,
   **AUC-PR**) y no supervisado (**Silhouette**, **WSSSE/codo**, **Davies-Bouldin**,
   **Calinski-Harabasz**), con nota de **escalabilidad**.
4. **Entrenamiento de Modelos de Aprendizaje** — `RandomForestClassifier` con **`CrossValidator` +
   `ParamGridBuilder`** (optimiza AUC-PR) y **control de sobre-ajuste** (gap train/test); `KMeans` con
   selección de *k*.
5. **Análisis de resultados** — fortalezas y áreas de oportunidad de cada modelo.

## Resultados

**Muestra y partición.** M = **49,715** registros; **desviación máxima** de proporciones M vs P =
**0.0018** (muestra representativa). Train/Test = **35,036 / 14,679** (70/30 estratificado, disjunto y
exhaustivo). Desbalance de la etiqueta ≈ **3.5 : 1** (77.8 % Tarjeta / 22.2 % NoTarjeta).

**Supervisado — `RandomForestClassifier`** (clase positiva = `NoTarjeta`, la minoritaria).
Hiperparámetros óptimos por validación cruzada: **`numTrees=80`, `maxDepth=10`** (AUC-PR cv = 0.602).

| Métrica (test) | Valor | | Métrica (test) | Valor |
|---|---|---|---|---|
| AUC-ROC | **0.737** | | F1 (NoTarjeta) | 0.502 |
| AUC-PR | **0.615** | | MCC | 0.496 |
| Accuracy | 0.843 | | Balanced Accuracy | 0.669 |
| Precisión (NoTarjeta) | 0.891 | | Recall (NoTarjeta) | 0.350 |

El **gap train−test** es pequeño (AUC-ROC 0.777 → 0.737), lo que indica que el modelo **generaliza**. La
*accuracy* (0.843) es engañosa por el desbalance: el **AUC-PR**, el **F1** y el **MCC** revelan que la
clase minoritaria (efectivo) es difícil de detectar (recall bajo) — el área de oportunidad principal.

**No supervisado — `KMeans`.** *k* óptimo = **2** (Silhouette = **0.770**), separando **trayectos cortos
urbanos** (≈2 mi, $13.8, 12 min) de **traslados largos/aeroportuarios** (≈13.6 mi, $58.5, 40 min).

## Mapeo a la rúbrica (cada criterio 20 %)

1. **Muestra M representativa** — §1: muestreo proporcional, dimensionamiento por estrato, desviación 0.0018.
2. **Train/Test** — §2: partición estratificada 70/30, disjunta, sin sesgo ni fuga.
3. **Selección de métricas** — §3: catálogo argumentado + escalabilidad para *big data*.
4. **Construcción de modelos** — §4: `CrossValidator` + malla de hiperparámetros + control de sobre-ajuste.
5. **Análisis de resultados** — §5: fortalezas y áreas de oportunidad por modelo.

## Cómo ejecutar

```bash
bash start_jupyter.sh         # descarga 3 meses de datos si faltan y abre JupyterLab
# Run → Restart Kernel and Run All
```

Entorno: PySpark local (`local[*]`, Java 17). Datos públicos NYC TLC; **no se versionan** (ver
`.gitignore`). El notebook se regenera de forma reproducible con:

```bash
python3 scripts/build_notebook.py
python3 -m jupyter nbconvert --to notebook --execute --inplace Metricas_A01795438.ipynb
```

## Estructura del repositorio

```
.
├── Metricas_A01795438.ipynb     # Notebook entregable — ejecutado con gráficos
├── README.md
├── start_jupyter.sh             # lanzador local (PySpark + Jupyter)
├── scripts/
│   └── build_notebook.py        # generador reproducible del notebook (nbformat)
└── .gitignore                   # excluye datos, secretos y artefactos
```

---

*Datos: NYC TLC Trip Record Data (dominio público). La base global D y su particionamiento se reutilizan
de la actividad previa del mismo curso.*
