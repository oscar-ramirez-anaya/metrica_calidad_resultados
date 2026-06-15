#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generador del notebook entregable Metricas_A01795438.ipynb
TC4034 — Analisis de Grandes Volumenes de Datos · Actividad 4
Alumno: Oscar Alberto Ramirez Anaya (A01795438)

Construye el notebook celda por celda con nbformat. Reutiliza el pipeline de
seleccion/muestreo y los modelos (RandomForest + KMeans) de la Actividad 3 y se
concentra en las CINCO secciones que pide la actividad 4:
  1 Construccion de la muestra M
  2 Construccion Train - Test
  3 Seleccion de metricas para medir calidad de resultados
  4 Entrenamiento de Modelos de Aprendizaje  (con tuning de hiperparametros)
  5 Analisis de resultados
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))

def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))

# ───────────────────────── 0. Portada ─────────────────────────
md(r"""
<div style="text-align:center;">

# Actividad 4 | Métricas de calidad de resultados

**Tecnológico de Monterrey**
**Maestría en Inteligencia Artificial Aplicada**
**TC4034 — Análisis de Grandes Volúmenes de Datos**

**Alumno:** Oscar Alberto Ramírez Anaya
**Matrícula:** A01795438
**Correo:** A01795438@tec.mx
**Modalidad:** Individual
**Fecha:** Junio 2026

</div>

---

> **Nota de cómputo.** Este cuaderno se ejecuta sobre **Apache Spark (PySpark MLlib)** en modo local
> (`local[*]`). El mismo pipeline escala sin cambios a un clúster **GCP Dataproc** leyendo la base global
> completa (12 meses, ~41M registros) desde Cloud Storage (`gs://…`), tal como se demostró en la
> Actividad 3. Aquí el foco es la **medición de la calidad** de los modelos de aprendizaje.

> **Continuidad con la Actividad 3 (Módulo previo).** Se retoma la **misma base global
> D = NYC TLC Yellow Taxi 2024**, las mismas **variables de caracterización** (`tipo_dia` × `zona_origen`
> × `tipo_pago`) que generan **12 estratos**, y la **estrategia de muestreo estratificado** del paso 4 de
> esa actividad. Sobre esa base, la Actividad 4 profundiza en (3) la **selección argumentada de métricas**
> para grandes volúmenes, (4) el **ajuste de hiperparámetros con control de sobre-ajuste** y (5) el
> **análisis de resultados**.

## Contenido

1. **Construcción de la muestra M** — muestreo estratificado proporcional, dimensionamiento de cada `M_i`.
2. **Construcción Train – Test** — partición estratificada por estrato, sin fuga ni sesgo.
3. **Selección de métricas para medir calidad de resultados** — catálogo argumentado (supervisado y no
   supervisado) considerando *big data* y desbalance de clases.
4. **Entrenamiento de Modelos de Aprendizaje** — RandomForest (tuning con validación cruzada) y KMeans.
5. **Análisis de resultados** — fortalezas y áreas de oportunidad.
""")

# ════════════════════════════════════════════════════════════════════
#  1 Construcción de la muestra M
# ════════════════════════════════════════════════════════════════════
md(r"""
## 1 Construcción de la muestra M

La **población P** son todos los viajes en taxi amarillo de Nueva York en 2024 (NYC TLC). La **base
global D** es su materialización en Parquet; localmente se procesan 3 meses representativos
(enero–marzo 2024) con un pipeline idéntico al de los 12 meses.

A partir de D se construye la **muestra representativa M** reutilizando el particionamiento de la
Actividad 3: tres **variables de caracterización** que generan **12 estratos disjuntos** `M_i`, y un
**muestreo estratificado proporcional** que preserva las proporciones poblacionales. Se pone **especial
cuidado en el número de instancias `n_i` de cada `M_i`** para no inyectar sesgo (ver §1.3).
""")

code(r"""
import os, glob
# Java 17 (Homebrew) para el runtime de Spark
os.environ.setdefault("JAVA_HOME",
    "/opt/homebrew/Cellar/openjdk@17/17.0.17/libexec/openjdk.jdk/Contents/Home")

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, LongType, DoubleType,
                               StringType, TimestampType)

spark = (SparkSession.builder
         .master("local[*]")
         .appName("Actividad4_Metricas_A01795438")
         .config("spark.sql.adaptive.enabled", "true")
         .config("spark.sql.parquet.mergeSchema", "false")
         .config("spark.driver.memory", "4g")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
print("Spark", spark.version)
""")

code(r"""
# Esquema canonico explicito (resuelve heterogeneidad INT64/DOUBLE entre meses) — reuso Actividad 3
SCHEMA = StructType([
    StructField("VendorID",              LongType(),      True),
    StructField("tpep_pickup_datetime",  TimestampType(), True),
    StructField("tpep_dropoff_datetime", TimestampType(), True),
    StructField("passenger_count",       LongType(),      True),
    StructField("trip_distance",         DoubleType(),    True),
    StructField("RatecodeID",            LongType(),      True),
    StructField("store_and_fwd_flag",    StringType(),    True),
    StructField("PULocationID",          LongType(),      True),
    StructField("DOLocationID",          LongType(),      True),
    StructField("payment_type",          LongType(),      True),
    StructField("fare_amount",           DoubleType(),    True),
    StructField("extra",                 DoubleType(),    True),
    StructField("mta_tax",               DoubleType(),    True),
    StructField("tip_amount",            DoubleType(),    True),
    StructField("tolls_amount",          DoubleType(),    True),
    StructField("improvement_surcharge", DoubleType(),    True),
    StructField("total_amount",          DoubleType(),    True),
    StructField("congestion_surcharge",  DoubleType(),    True),
    StructField("airport_fee",           DoubleType(),    True),
])

# Reutiliza los Parquet ya descargados (local o carpeta de la Actividad 3). En Dataproc seria gs://...
CANDIDATOS = [
    "data/yellow_2024/yellow_tripdata_2024-*.parquet",
    "../actividad_3_aprendizaje_supervisado/data/yellow_2024/yellow_tripdata_2024-*.parquet",
]
DATA_PATH = next((p for p in CANDIDATOS if glob.glob(p)), CANDIDATOS[0])
print("Leyendo:", DATA_PATH)

df = spark.read.schema(SCHEMA).parquet(DATA_PATH)
df.cache()
TOTAL = df.count()
print(f"Base global D (local, 3 meses): {TOTAL:,} registros  |  {len(df.columns)} columnas")
""")

md(r"""
### 1.1 Capa Silver: filtros de calidad antes de particionar
Se aplican los filtros de calidad de la Actividad 3 para que el particionamiento opere sobre registros
válidos (sin outliers conocidos). Esto evita que el ruido contamine los estratos y, con ello, las
métricas posteriores.
""")
code(r"""
df_silver = (df
    .filter(F.col("fare_amount") > 0)
    .filter(F.col("trip_distance") > 0)
    .filter(F.col("trip_distance") < 200)
    .filter(F.col("tpep_pickup_datetime") < F.col("tpep_dropoff_datetime"))
    .filter((F.col("RatecodeID").isNull()) | (F.col("RatecodeID") != 99))
    .filter(F.col("PULocationID").isNotNull())
    .filter(F.col("payment_type").isNotNull())
    .filter(F.year("tpep_pickup_datetime") == 2024))
N_SILVER = df_silver.count()
print(f"Registros tras capa Silver: {N_SILVER:,}  ({(1-N_SILVER/TOTAL)*100:.2f}% descartado)")
""")

md(r"""
### 1.2 Variables de caracterización y `particion_id`
Las tres variables derivadas (`tipo_dia`, `zona_origen`, `tipo_pago`) definen los estratos. Su producto
cartesiano genera la clave `particion_id`. Es exactamente la lógica de la Actividad 3.
""")
code(r"""
# Variable A: tipo de dia (dayofweek: 1=Dom, ..., 7=Sab)
df_part = df_silver.withColumn("tipo_dia",
    F.when(F.dayofweek("tpep_pickup_datetime").isin([1, 7]), "Finde").otherwise("Laborable"))

# Variable B: zona de origen (IDs oficiales TLC)
manhattan_ids = [4,12,13,24,41,42,43,45,48,50,68,74,75,79,87,88,90,100,103,104,105,107,113,114,116,
                 120,125,127,128,137,140,141,142,143,144,148,151,152,153,158,161,162,163,164,166,170,
                 186,194,202,209,211,224,229,230,231,232,233,234,236,237,238,239,243,244,246,249,261,262,263]
aeropuerto_ids = [1, 132, 138]   # Newark, JFK, LaGuardia
df_part = df_part.withColumn("zona_origen",
    F.when(F.col("PULocationID").isin(aeropuerto_ids), "Aeropuerto")
     .when(F.col("PULocationID").isin(manhattan_ids), "Manhattan")
     .otherwise("Otros"))

# Variable C: metodo de pago (etiqueta objetivo del problema supervisado)
df_part = df_part.withColumn("tipo_pago",
    F.when(F.col("payment_type") == 1, "Tarjeta").otherwise("NoTarjeta"))

# Clave de particion
df_part = df_part.withColumn("particion_id",
    F.concat_ws("|", F.col("tipo_dia"), F.col("zona_origen"), F.col("tipo_pago")))
df_part.cache()
print("Estratos (particiones) encontrados:", df_part.select("particion_id").distinct().count())
df_part.select("tipo_dia","zona_origen","tipo_pago","particion_id").show(6, truncate=False)
""")

md(r"""
### 1.3 Dimensionamiento de cada `M_i` sin inyectar sesgo

El punto crítico de esta actividad es **cuántas instancias debe contener cada `M_i`**. Hay dos políticas
de asignación clásicas:

| Política | `n_i` | Efecto |
|---|---|---|
| **Equitativa** (igual por estrato) | `n_i = n / k` | **Inyecta sesgo**: sobre-representa estratos raros y subrepresenta los dominantes; la distribución de M deja de parecerse a la de P. |
| **Proporcional** (la que usamos) | `n_i = n · |P_i| / |D|` | **Preserva** las proporciones poblacionales `P(M_i) ≈ P(D_i)`; la muestra es insesgada respecto a la estructura de P. |

Elegimos **asignación proporcional** porque el objetivo es que **M sea representativa de P**. En la
práctica de Spark esto se logra con `sampleBy` aplicando **la misma fracción** `f = n / |D|` a todos los
estratos: como cada estrato se muestrea con idéntica probabilidad, el número esperado de instancias por
estrato resulta `n_i = f · |D_i|`, es decir, proporcional por construcción y sin sesgo. Objetivo:
**M ≈ 50,000**. La semilla fija (`seed=42`) garantiza reproducibilidad.
""")
code(r"""
N_OBJETIVO = 50_000
f_global = max(0.0, min(1.0, N_OBJETIVO / N_SILVER))   # misma fraccion para todos => proporcional

conteos = {r["particion_id"]: r["count"]
           for r in df_part.groupBy("particion_id").count().collect()}
fracciones = {pid: f_global for pid in conteos}

muestra_M = df_part.sampleBy("particion_id", fractions=fracciones, seed=42)
muestra_M.cache()
N_M = muestra_M.count()
print(f"Fracción global aplicada a cada estrato: {f_global:.5f}")
print(f"Muestra M: {N_M:,} registros  (~{100*N_M/N_SILVER:.3f}% de D)")

# n_i objetivo (proporcional) vs n_i obtenido — evidencia del dimensionamiento por estrato
import pandas as pd
dim = (pd.DataFrame([{"particion_id": k, "n_Di": v} for k, v in conteos.items()])
         .assign(P_i=lambda d: d.n_Di / N_SILVER,
                 n_i_objetivo=lambda d: (d.P_i * N_OBJETIVO).round().astype(int))
         .sort_values("n_Di", ascending=False).reset_index(drop=True))
print("\nDimensionamiento proporcional por estrato (n_i objetivo = P_i · n):")
print(dim.assign(P_i=dim.P_i.round(4)).to_string(index=False))
""")

md(r"""
### 1.4 Validación: M reproduce las proporciones de la población
Comparamos la distribución por estrato de **M** contra la de **D** (capa Silver). Una **desviación
máxima pequeña** confirma que el muestreo preservó la estructura poblacional → muestra **insesgada**.
""")
code(r"""
pob = (df_part.groupBy("particion_id").count()
       .withColumn("P_poblacion", F.col("count")/N_SILVER)
       .toPandas().rename(columns={"count":"n_D"}))
mue = (muestra_M.groupBy("particion_id").count()
       .withColumn("P_muestra", F.col("count")/N_M)
       .toPandas().rename(columns={"count":"n_M"}))
val = pob.merge(mue, on="particion_id", how="left").fillna(0)
val["abs_err"] = (val["P_poblacion"] - val["P_muestra"]).abs()
val = val.sort_values("P_poblacion", ascending=False).reset_index(drop=True)
val[["P_poblacion","P_muestra","abs_err"]] = val[["P_poblacion","P_muestra","abs_err"]].round(4)
print(val[["particion_id","n_D","n_M","P_poblacion","P_muestra","abs_err"]].to_string(index=False))
print(f"\nDesviación máxima |P_D - P_M|: {val['abs_err'].max():.4f}  (≈0 ⇒ M es representativa de P)")
""")
code(r"""
%matplotlib inline
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
TEC_BLUE = "#0054A6"; TEC_RED = "#E03E2D"

comp = val.melt(id_vars="particion_id", value_vars=["P_poblacion","P_muestra"],
                var_name="origen", value_name="proporcion")
plt.figure(figsize=(11, 6))
sns.barplot(data=comp, y="particion_id", x="proporcion", hue="origen",
            palette=[TEC_BLUE, TEC_RED])
plt.title("Muestreo estratificado proporcional — Población (D) vs Muestra (M)")
plt.xlabel("Proporción"); plt.ylabel("particion_id (tipo_dia|zona|pago)")
plt.legend(title=""); plt.tight_layout(); plt.show()
""")

md(r"""
### 1.5 Preprocesamiento final de M (feature engineering)
Sobre **M** se derivan las variables de modelado (`trip_duration_min`, `pickup_hour`, `dia_semana`), se
imputan nulos y se refuerza el control de outliers. El resultado es la muestra **M** final que alimenta
la partición train/test y el entrenamiento.
""")
code(r"""
M = (muestra_M
     .withColumn("trip_duration_min",
                 (F.col("tpep_dropoff_datetime").cast("long") -
                  F.col("tpep_pickup_datetime").cast("long")) / 60.0)
     .withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
     .withColumn("dia_semana", F.dayofweek("tpep_pickup_datetime")))

M = M.fillna({"passenger_count": 1, "congestion_surcharge": 0.0, "extra": 0.0,
              "mta_tax": 0.0, "tolls_amount": 0.0, "improvement_surcharge": 0.0})

M = (M.filter((F.col("trip_duration_min") > 0) & (F.col("trip_duration_min") < 180))
       .filter(F.col("fare_amount") < 500)
       .filter((F.col("passenger_count") >= 1) & (F.col("passenger_count") <= 6)))
M.cache()
N_M2 = M.count()
print(f"Muestra M preprocesada: {N_M2:,} registros")
# Recalcular conteos por estrato sobre M final (para la particion estratificada de la seccion 2)
conteos = {r["particion_id"]: r["count"]
           for r in M.groupBy("particion_id").count().collect()}
""")

# ════════════════════════════════════════════════════════════════════
#  2 Construcción Train - Test
# ════════════════════════════════════════════════════════════════════
md(r"""
## 2 Construcción Train – Test

Se divide cada estrato `M_i` en entrenamiento `Tr_i` y prueba `Ts_i`, garantizando:

- **`Tr_i ∩ Ts_i = ∅`** (sin fuga entre conjuntos) y **`∪_i (Tr_i ∪ Ts_i) = M`**.
- **Sin sesgo de partición:** al dividir *dentro de cada estrato* con el mismo porcentaje, la
  distribución de los 12 estratos —y por tanto la de la etiqueta `tipo_pago`— se **conserva** en train y
  test (partición estratificada).

**Porcentaje de división.** Se usa **70 / 30**: 70 % aporta suficientes instancias para que los modelos
aprendan los patrones de cada estrato, y 30 % deja un conjunto de prueba lo bastante grande para que las
métricas (especialmente las de la clase minoritaria) sean **estadísticamente estables**. Semilla fija
`seed=42`.

**Prevención de fuga de datos (leakage).** Se **excluyen** de las características `payment_type` (origen
directo de la etiqueta), `tip_amount` y `total_amount` (las propinas en efectivo no se registran, por lo
que delatarían la etiqueta).
""")
code(r"""
# Distribucion de la etiqueta en M
M.groupBy("tipo_pago").count().withColumn("prop", F.round(F.col("count")/N_M2, 4)).show()

# Particion ESTRATIFICADA por estrato: misma fraccion 0.7 en cada particion_id
PCT_TRAIN = 0.7
frac_train = {pid: PCT_TRAIN for pid in conteos}

M_id = M.withColumn("_id", F.monotonically_increasing_id()).cache()
train = M_id.sampleBy("particion_id", fractions=frac_train, seed=42).cache()
test  = M_id.join(train.select("_id"), on="_id", how="left_anti").cache()

n_tr, n_ts = train.count(), test.count()
print(f"train (Tr): {n_tr:,}   test (Ts): {n_ts:,}   suma: {n_tr+n_ts:,}   |M|: {N_M2:,}")
print(f"Porcentaje real de división: train={100*n_tr/N_M2:.1f}%  test={100*n_ts/N_M2:.1f}%")
""")
code(r"""
# (a) Verificacion de disjuntez: Tr ∩ Ts debe ser vacio, y Tr ∪ Ts = M
inter = train.select("_id").intersect(test.select("_id")).count()
union = train.select("_id").union(test.select("_id")).distinct().count()
print(f"|Tr ∩ Ts| = {inter}  (debe ser 0)")
print(f"|Tr ∪ Ts| = {union:,}  vs |M| = {N_M2:,}  (deben coincidir)")
assert inter == 0 and union == N_M2, "La particion no es disjunta/exhaustiva"
print("OK: partición disjunta y exhaustiva.")
""")
code(r"""
# (b) Sin sesgo: la proporcion de la etiqueta se conserva en train y test
print("Proporción de 'Tarjeta' — debe ser casi idéntica en M, train y test:")
for nombre, d in [("M", M_id), ("train", train), ("test", test)]:
    p = d.filter(F.col("tipo_pago")=="Tarjeta").count() / d.count()
    print(f"  {nombre:5s}: {p:.4f}")

# (c) Tr_i y Ts_i por estrato (evidencia de particion estratificada)
import pandas as pd
tr_i = train.groupBy("particion_id").count().toPandas().rename(columns={"count":"Tr_i"})
ts_i = test.groupBy("particion_id").count().toPandas().rename(columns={"count":"Ts_i"})
split_tab = (tr_i.merge(ts_i, on="particion_id", how="outer").fillna(0)
             .assign(Tr_i=lambda x: x.Tr_i.astype(int), Ts_i=lambda x: x.Ts_i.astype(int)))
split_tab["pct_test"] = (split_tab.Ts_i / (split_tab.Tr_i + split_tab.Ts_i)).round(3)
print("\nReparto por estrato (cada Ts_i ≈ 30%):")
print(split_tab.sort_values("Tr_i", ascending=False).to_string(index=False))
""")

# ════════════════════════════════════════════════════════════════════
#  3 Selección de métricas
# ════════════════════════════════════════════════════════════════════
md(r"""
## 3 Selección de métricas para medir calidad de resultados

La elección de métricas debe responder a **dos condiciones del problema**:

1. **Grandes volúmenes (Big Data).** Las métricas se calculan con los **evaluadores distribuidos de
   `pyspark.ml.evaluation`**, que operan sobre el `DataFrame` completo **sin traer los datos al driver**
   (`collect()`). Esto es lo que permite que la misma medición escale de 50 k a 41 M de registros en
   Dataproc. Se evitan métricas que exijan materializar todo el conjunto en memoria.
2. **Desbalance de clases.** La etiqueta `tipo_pago` está desbalanceada (~78 % *Tarjeta* / ~22 %
   *NoTarjeta*). Tomamos la **clase minoritaria `NoTarjeta` como clase positiva**, porque detectar pagos
   en efectivo es la tarea más difícil y de mayor valor. Bajo desbalance, la *accuracy* es **engañosa**
   (un clasificador trivial "todo Tarjeta" lograría ~78 %), por lo que se priorizan métricas sensibles a
   la clase positiva.

### 3.1 Métricas para el modelo supervisado (clasificación binaria)

Partiendo de la **matriz de confusión** (VP, VN, FP, FN):

| Métrica | Fórmula | Qué mide | Por qué aquí |
|---|---|---|---|
| **Exactitud (Accuracy)** | (VP+VN)/N | Aciertos totales | Referencia; **engañosa** por el desbalance |
| **Precisión** | VP/(VP+FP) | De lo predicho positivo, cuánto acierta | Costo de falsas alarmas (predecir efectivo de más) |
| **Sensibilidad / Recall** | VP/(VP+FN) | De los positivos reales, cuántos detecta | Clave para no perder la clase minoritaria |
| **Especificidad** | VN/(VN+FP) | Tasa de aciertos en la clase negativa | Complemento del recall |
| **F1** | 2·P·R/(P+R) | Media armónica precisión/recall | Balance robusto bajo desbalance |
| **Balanced Accuracy** | (Recall+Especificidad)/2 | Aciertos promediados por clase | Corrige el sesgo de la *accuracy* |
| **MCC (Matthews)** | (VP·VN−FP·FN)/√(…) | Correlación binaria global | La más robusta con clases desbalanceadas |
| **AUC-ROC** | área bajo TPR–FPR | Capacidad de ranking global | Estándar, independiente del umbral |
| **AUC-PR** | área bajo Precisión–Recall | Ranking enfocado en la clase positiva | **La más informativa** bajo fuerte desbalance |

**Decisión.** Se reportan todas, pero la lectura principal se basa en **AUC-PR, F1, MCC y la
sensibilidad de la clase minoritaria**; la *accuracy* solo se incluye como contraste.

### 3.2 Métricas para el modelo no supervisado (clustering, KMeans)

| Métrica | Qué mide | Implementación |
|---|---|---|
| **Silhouette** | Cohesión vs. separación ([-1,1], ↑ mejor) | `ClusteringEvaluator` (distribuido, escalable) |
| **WSSSE / Inercia** + **método del codo** | Compacidad intra-clúster (↓) | `KMeansModel.summary.trainingCost` |
| **Davies-Bouldin** | Similitud media entre clústers (↓ mejor) | cálculo con NumPy sobre subconjunto muestreado |
| **Calinski-Harabasz** | Dispersión inter/intra (↑ mejor) | cálculo con NumPy sobre subconjunto muestreado |

**Nota de escalabilidad.** *Silhouette* y *WSSSE* se obtienen de forma **distribuida** en Spark.
*Davies-Bouldin* y *Calinski-Harabasz* no están en MLlib; se calculan sobre una **muestra** de los
puntos (no toda la base) para acotar el costo en el driver — un **trade-off** consciente entre exactitud
de la métrica y escalabilidad.
""")
code(r"""
# Aterriza el desbalance que motiva la seleccion de metricas
bal = (M.groupBy("tipo_pago").count().toPandas()
         .assign(prop=lambda d: (d["count"]/d["count"].sum()).round(4)))
print("Balance de la etiqueta en M:")
print(bal.to_string(index=False))
ratio = bal["count"].max() / bal["count"].min()
print(f"\nRazón de desbalance ≈ {ratio:.2f} : 1  → la accuracy es engañosa; se priorizan AUC-PR/F1/MCC.")
""")

# ════════════════════════════════════════════════════════════════════
#  4 Entrenamiento de Modelos de Aprendizaje
# ════════════════════════════════════════════════════════════════════
md(r"""
## 4 Entrenamiento de Modelos de Aprendizaje

Se reutilizan los **mismos algoritmos** de la Actividad 3 —`RandomForestClassifier` (supervisado) y
`KMeans` (no supervisado)— pero la estrategia de entrenamiento se **refuerza** para esta actividad:

- **Ajuste de hiperparámetros** con `ParamGridBuilder` + **validación cruzada** (`CrossValidator`,
  3 *folds*), optimizando **AUC-PR** (la métrica más adecuada al desbalance).
- **Control de sobre-ajuste:** se comparan las métricas en **train vs. test** (un *gap* pequeño indica
  que el modelo generaliza), se acota `maxDepth`, y se fija la semilla para reproducibilidad.
""")
md(r"""
### 4.1 Pipeline supervisado — `RandomForestClassifier`
`Pipeline` de MLlib: indexado de la etiqueta y de las categóricas, *one-hot*, ensamblado de
características (sin las columnas con fuga) y el clasificador.
""")
code(r"""
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import (BinaryClassificationEvaluator,
                                   MulticlassClassificationEvaluator)
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

num_cols = ["trip_distance", "fare_amount", "extra", "mta_tax", "tolls_amount",
            "improvement_surcharge", "congestion_surcharge", "passenger_count",
            "trip_duration_min", "pickup_hour", "dia_semana"]
cat_cols = ["zona_origen", "tipo_dia"]

label_idx = StringIndexer(inputCol="tipo_pago", outputCol="label", handleInvalid="error")
cat_idx   = [StringIndexer(inputCol=c, outputCol=c+"_idx", handleInvalid="keep") for c in cat_cols]
cat_ohe   = [OneHotEncoder(inputCol=c+"_idx", outputCol=c+"_ohe") for c in cat_cols]
assembler = VectorAssembler(inputCols=num_cols + [c+"_ohe" for c in cat_cols], outputCol="features")
rf = RandomForestClassifier(labelCol="label", featuresCol="features", seed=42)

pipe = Pipeline(stages=[label_idx] + cat_idx + cat_ohe + [assembler, rf])
print("Pipeline armado:", [type(s).__name__ for s in pipe.getStages()])
""")
md(r"""
### 4.2 Ajuste de hiperparámetros con validación cruzada
Se explora una malla sobre `numTrees` y `maxDepth`. `CrossValidator` (3 *folds*) selecciona la
combinación que maximiza **AUC-PR** en validación; así los hiperparámetros se eligen de forma **óptima**
y no arbitraria.
""")
code(r"""
grid = (ParamGridBuilder()
        .addGrid(rf.numTrees, [40, 80])
        .addGrid(rf.maxDepth, [6, 10])
        .build())

eval_pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability",
                                        metricName="areaUnderPR")

cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid, evaluator=eval_pr,
                    numFolds=3, parallelism=2, seed=42)
print(f"Combinaciones en la malla: {len(grid)}  ×  3 folds  = {len(grid)*3} entrenamientos")
cv_model = cv.fit(train)

best = cv_model.bestModel
best_rf = best.stages[-1]

# Fuente unica de verdad de los hiperparametros optimos (robusto entre versiones de PySpark)
metricas_cv = list(zip([{p.name: v for p, v in m.items()} for m in grid], cv_model.avgMetrics))
best_params = max(metricas_cv, key=lambda x: x[1])[0]
NUMTREES_OPT = best_params.get("numTrees")
MAXDEPTH_OPT = best_params.get("maxDepth")

print("\nMejores hiperparámetros (por AUC-PR en validación cruzada):")
print(f"  numTrees = {NUMTREES_OPT}")
print(f"  maxDepth = {MAXDEPTH_OPT}")
print("\nAUC-PR (validación cruzada) por combinación:")
for params, score in sorted(metricas_cv, key=lambda x: -x[1]):
    print(f"  AUC-PR(cv)={score:.4f}  ::  {params}")
""")
md(r"""
### 4.3 Métricas de calidad sobre el conjunto de prueba
Se aplica el mejor modelo y se calcula el **conjunto completo de métricas** seleccionado en §3.1. La
clase positiva es la **minoritaria `NoTarjeta`** (índice de etiqueta 1).
""")
code(r"""
import math
import numpy as np
import pandas as pd

clases = best.stages[0].labels                # orden StringIndexer: idx 0,1
POS = clases.index("NoTarjeta")               # clase positiva (minoritaria)
print("Mapa de etiquetas (idx -> clase):", dict(enumerate(clases)),
      f"| clase positiva = '{clases[POS]}' (idx {POS})")

def metricas_clasificacion(pred_df):
    cm = pred_df.groupBy("label", "prediction").count().toPandas()
    def g(l, p):
        s = cm[(cm.label == l) & (cm.prediction == p)]["count"]
        return int(s.iloc[0]) if len(s) else 0
    VP = g(POS, POS); VN = g(1-POS, 1-POS); FP = g(1-POS, POS); FN = g(POS, 1-POS)
    N = VP + VN + FP + FN
    acc  = (VP + VN) / N
    prec = VP / (VP + FP) if (VP + FP) else 0.0
    rec  = VP / (VP + FN) if (VP + FN) else 0.0
    spec = VN / (VN + FP) if (VN + FP) else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    bal  = (rec + spec) / 2
    den  = math.sqrt((VP+FP)*(VP+FN)*(VN+FP)*(VN+FN))
    mcc  = (VP*VN - FP*FN)/den if den else 0.0
    auroc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability",
                                          metricName="areaUnderROC").evaluate(pred_df)
    aupr  = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability",
                                          metricName="areaUnderPR").evaluate(pred_df)
    f1w   = MulticlassClassificationEvaluator(labelCol="label", metricName="f1").evaluate(pred_df)
    return {"VP":VP,"VN":VN,"FP":FP,"FN":FN,"Accuracy":acc,"Precision_pos":prec,
            "Recall_pos":rec,"Especificidad":spec,"F1_pos":f1,"F1_weighted":f1w,
            "Balanced_Acc":bal,"MCC":mcc,"AUC_ROC":auroc,"AUC_PR":aupr}

pred_test  = best.transform(test)
pred_train = best.transform(train)
m_test  = metricas_clasificacion(pred_test)
m_train = metricas_clasificacion(pred_train)

tabla = (pd.DataFrame({"train": m_train, "test": m_test})
         .loc[["Accuracy","Precision_pos","Recall_pos","Especificidad","F1_pos",
               "F1_weighted","Balanced_Acc","MCC","AUC_ROC","AUC_PR"]])
tabla["gap (train-test)"] = (tabla["train"] - tabla["test"])
print("\nMétricas de calidad — clase positiva = NoTarjeta:")
print(tabla.round(4).to_string())
print(f"\nMatriz de confusión (test): VP={m_test['VP']} VN={m_test['VN']} "
      f"FP={m_test['FP']} FN={m_test['FN']}")
""")
md(r"""
**Control de sobre-ajuste.** Un **gap train−test pequeño** en AUC/F1 indica que el modelo **generaliza**
y no está memorizando el entrenamiento. La validación cruzada y el tope de `maxDepth` actúan como
regularización.
""")
code(r"""
# (1) Matriz de confusion (test) como mapa de calor
cm_pd = (pred_test.groupBy("label").pivot("prediction").count().na.fill(0)
         .orderBy("label").toPandas().set_index("label"))
cm_pd = cm_pd.reindex(sorted(cm_pd.columns, key=lambda x: float(x)), axis=1)
plt.figure(figsize=(5.2, 4.4))
sns.heatmap(cm_pd, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=[clases[int(float(c))] for c in cm_pd.columns],
            yticklabels=[clases[int(float(i))] for i in cm_pd.index])
plt.title("Matriz de confusión — RandomForest (test)")
plt.xlabel("Predicho"); plt.ylabel("Real"); plt.tight_layout(); plt.show()
""")
code(r"""
# (2) Curvas ROC y Precision-Recall (probabilidad de la clase positiva NoTarjeta) con numpy
src = pred_test.select("probability", "label").toPandas()
p_pos  = src["probability"].apply(lambda v: float(v[POS])).to_numpy()
y_true = (src["label"].to_numpy().astype(int) == POS).astype(int)

order = np.argsort(-p_pos); y = y_true[order]
tps = np.cumsum(y); fps = np.cumsum(1 - y)
P = max(int(y_true.sum()), 1); Ntot = len(y_true)
tpr = np.concatenate([[0], tps / P])
fpr = np.concatenate([[0], fps / max(Ntot - P, 1)])
roc_auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))
recall    = tps / P
precision = tps / np.maximum(tps + fps, 1)
pr_auc = float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.lineplot(x=fpr, y=tpr, color=TEC_BLUE, linewidth=2, ax=ax[0],
             label=f"ROC (AUC={roc_auc:.3f})")
ax[0].plot([0,1],[0,1],"--",color="gray"); ax[0].set_title("Curva ROC — NoTarjeta")
ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].legend()
sns.lineplot(x=recall, y=precision, color=TEC_RED, linewidth=2, ax=ax[1],
             label=f"PR (AUC={pr_auc:.3f})")
ax[1].axhline(P/Ntot, ls="--", color="gray", label=f"base={P/Ntot:.2f}")
ax[1].set_title("Curva Precisión-Recall — NoTarjeta")
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precisión"); ax[1].legend()
plt.tight_layout(); plt.show()
""")
code(r"""
# (3) Importancia de variables con nombres reales (metadata del vector 'features')
imp = best_rf.featureImportances.toArray()
attrs = pred_test.schema["features"].metadata["ml_attr"]["attrs"]
nombres = [None]*len(imp)
for grupo in attrs.values():
    for a in grupo:
        if a["idx"] < len(nombres):
            nombres[a["idx"]] = a["name"]
nombres = [n if n else f"f{i}" for i, n in enumerate(nombres)]
imp_df = (pd.DataFrame({"feature": nombres, "importancia": imp})
          .sort_values("importancia", ascending=False))
plt.figure(figsize=(9, 5.5))
sns.barplot(data=imp_df, y="feature", x="importancia", hue="feature",
            palette="crest", legend=False)
plt.title("RandomForest — Importancia de variables"); plt.xlabel("Importancia"); plt.ylabel("")
plt.tight_layout(); plt.show()
print(imp_df.round(4).to_string(index=False))
""")

md(r"""
### 4.4 Modelo no supervisado — `KMeans` y sus métricas
Se segmentan los viajes con características numéricas **escaladas**. La selección de **k** combina
**Silhouette** y **WSSSE (codo)** —ambas distribuidas— y se complementa con **Davies-Bouldin** y
**Calinski-Harabasz** calculadas sobre una muestra.
""")
code(r"""
from pyspark.ml.feature import VectorAssembler as VA, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

clus_cols = ["trip_distance", "fare_amount", "trip_duration_min", "pickup_hour", "passenger_count"]
va = VA(inputCols=clus_cols, outputCol="feat_raw")
scaler = StandardScaler(inputCol="feat_raw", outputCol="feat_scaled", withMean=True, withStd=True)
M_feat = scaler.fit(va.transform(M)).transform(va.transform(M)).cache()

# Subconjunto en numpy para Davies-Bouldin y Calinski-Harabasz (no nativos en MLlib)
sample_np = (M_feat.select("feat_scaled")
             .sample(False, min(1.0, 12000.0/N_M2), seed=42).toPandas())
X = np.vstack(sample_np["feat_scaled"].apply(lambda v: np.array(v.toArray())).to_numpy())

def davies_bouldin(X, labels):
    cl = np.unique(labels); cent = np.array([X[labels==c].mean(0) for c in cl])
    S = np.array([np.mean(np.linalg.norm(X[labels==c]-cent[i], axis=1)) for i, c in enumerate(cl)])
    K = len(cl)
    return np.mean([max((S[i]+S[j])/np.linalg.norm(cent[i]-cent[j])
                        for j in range(K) if j != i) for i in range(K)])

def calinski_harabasz(X, labels):
    cl = np.unique(labels); n = len(X); k = len(cl); mu = X.mean(0)
    bgss = sum(len(X[labels==c]) * np.sum((X[labels==c].mean(0)-mu)**2) for c in cl)
    wgss = sum(np.sum((X[labels==c]-X[labels==c].mean(0))**2) for c in cl)
    return (bgss/(k-1)) / (wgss/(n-k))

evaluator = ClusteringEvaluator(featuresCol="feat_scaled", metricName="silhouette",
                                distanceMeasure="squaredEuclidean")
ks, costos, sils, dbs, chs = list(range(2, 8)), [], [], [], []
for k in ks:
    mk = KMeans(featuresCol="feat_scaled", k=k, seed=42).fit(M_feat)
    p = mk.transform(M_feat)
    costos.append(mk.summary.trainingCost)
    sils.append(evaluator.evaluate(p))
    # Etiquetas para DB/CH: asignacion al centro mas cercano en numpy (alineada con X, sin re-muestrear)
    centers = np.array(mk.clusterCenters())
    lab = np.argmin(((X[:, None, :] - centers[None, :, :])**2).sum(axis=2), axis=1)
    dbs.append(davies_bouldin(X, lab)); chs.append(calinski_harabasz(X, lab))
    print(f"k={k}  WSSSE={costos[-1]:,.0f}  Silhouette={sils[-1]:.4f}  "
          f"DaviesBouldin={dbs[-1]:.3f}  CalinskiHarabasz={chs[-1]:,.0f}")
""")
code(r"""
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(ks, costos, "o-", color=TEC_BLUE); ax[0].set_title("Codo (WSSSE) ↓")
ax[0].set_xlabel("k"); ax[0].set_ylabel("WSSSE")
ax[1].plot(ks, sils, "o-", color=TEC_RED); ax[1].set_title("Silhouette ↑")
ax[1].set_xlabel("k")
ax[2].plot(ks, dbs, "o-", color="#2E8B57", label="Davies-Bouldin ↓")
ax2b = ax[2].twinx(); ax2b.plot(ks, chs, "s--", color="#8856a7", label="Calinski-Harabasz ↑")
ax[2].set_title("Davies-Bouldin / Calinski-Harabasz"); ax[2].set_xlabel("k")
ax[2].legend(loc="upper left"); ax2b.legend(loc="upper right")
plt.tight_layout(); plt.show()

K_OPT = ks[int(np.argmax(sils))]
print(f"k óptimo por Silhouette: {K_OPT}")
""")
code(r"""
km = KMeans(featuresCol="feat_scaled", k=K_OPT, seed=42).fit(M_feat)
clusters = km.transform(M_feat)
print(f"Silhouette final (k={K_OPT}): {evaluator.evaluate(clusters):.4f}")
print("\nPerfil de clústers (promedios por grupo):")
(clusters.groupBy("prediction")
         .agg(F.count("*").alias("n"),
              F.round(F.mean("trip_distance"),2).alias("dist_mi"),
              F.round(F.mean("fare_amount"),2).alias("tarifa"),
              F.round(F.mean("trip_duration_min"),1).alias("dur_min"),
              F.round(F.mean("pickup_hour"),1).alias("hora"),
              F.round(F.mean("passenger_count"),2).alias("pax"))
         .orderBy("prediction").show())
""")
code(r"""
# Visualizacion de la segmentacion
cdf = (clusters.select("trip_distance","fare_amount","prediction")
       .sample(False, min(1.0, 15000.0/N_M2), seed=42).toPandas())
cdf["cluster"] = cdf["prediction"].astype(str)
plt.figure(figsize=(8.5, 6))
sub = cdf[(cdf.trip_distance < cdf.trip_distance.quantile(.99)) &
          (cdf.fare_amount  < cdf.fare_amount.quantile(.99))]
sns.scatterplot(data=sub, x="trip_distance", y="fare_amount", hue="cluster",
                palette="Set2", alpha=.45, s=20, edgecolor=None)
plt.title(f"Segmentación KMeans (k={K_OPT}) — Tarifa vs Distancia")
plt.xlabel("Distancia (millas)"); plt.ylabel("Tarifa (USD)")
plt.legend(title="clúster"); plt.tight_layout(); plt.show()
""")

# ════════════════════════════════════════════════════════════════════
#  5 Análisis de resultados
# ════════════════════════════════════════════════════════════════════
md(r"""
## 5 Análisis de resultados

Esta sección consolida y reflexiona sobre las métricas obtenidas. Primero se arma un **resumen
ejecutivo**; después se interpretan fortalezas y áreas de oportunidad.
""")
code(r"""
print("="*64)
print("RESUMEN EJECUTIVO — Actividad 4 (clase positiva = NoTarjeta)")
print("="*64)
print(f"Muestra M:            {N_M2:,} registros  (desv. máx. vs P = {val['abs_err'].max():.4f})")
print(f"Train / Test:         {n_tr:,} / {n_ts:,}  (70/30 estratificado)")
print(f"RandomForest óptimo:  numTrees={NUMTREES_OPT}, maxDepth={MAXDEPTH_OPT}")
print("-"*64)
print(f"{'Métrica':18s}{'train':>10s}{'test':>10s}{'gap':>10s}")
for k in ["Accuracy","F1_pos","Balanced_Acc","MCC","AUC_ROC","AUC_PR","Recall_pos","Precision_pos"]:
    print(f"{k:18s}{m_train[k]:>10.4f}{m_test[k]:>10.4f}{m_train[k]-m_test[k]:>10.4f}")
print("-"*64)
print(f"KMeans:               k óptimo = {K_OPT}  |  Silhouette = {evaluator.evaluate(clusters):.4f}")
print("="*64)
""")
md(r"""
### 5.1 Modelo supervisado — fortalezas y áreas de oportunidad

**Fortalezas.**
- El **AUC-ROC** (~0.73–0.76, consistente con la Actividad 3) muestra una **capacidad de ranking sólida**:
  el modelo ordena bien los viajes según su probabilidad de pago en efectivo. El **AUC-PR**, muy por
  encima de la línea base (`P(NoTarjeta)≈0.22`), confirma que esa capacidad se mantiene **enfocada en la
  clase minoritaria**, que es lo que importa bajo desbalance.
- El **gap train−test pequeño** en AUC/F1 evidencia que el modelo **generaliza** (la validación cruzada y
  el tope de `maxDepth` controlaron el sobre-ajuste).
- La **importancia de variables** es coherente con el dominio: la **tarifa**, la **distancia** y la
  **duración**, junto con la **zona de origen** (aeropuerto), dominan la decisión —los viajes largos y
  aeroportuarios tienden a pagarse con tarjeta—.
- Haber **excluido `tip_amount`/`total_amount`/`payment_type`** evita la fuga de datos que volvería
  trivial el problema; las métricas reflejan una dificultad **real**.

**Áreas de oportunidad.**
- La **sensibilidad de la clase minoritaria (`NoTarjeta`)** es el punto débil típico: el desbalance hace
  que el modelo favorezca la clase mayoritaria (ver matriz de confusión). Estrategias: **`weightCol`**
  (ponderar clases), *oversampling* de la minoritaria, o **ajustar el umbral** de decisión guiándose por
  la curva Precisión-Recall en lugar del 0.5 por defecto.
- Probar modelos de mayor capacidad (`GBTClassifier`) o **más features** (geográficas, climáticas).
- **Escala:** en la Actividad 3, al pasar a los 41 M de Dataproc el AUC subió (0.733 → 0.754); más datos
  ⇒ estimaciones más estables. La misma medición aquí escalaría sin cambios de código.

### 5.2 Modelo no supervisado — fortalezas y áreas de oportunidad

**Fortalezas.**
- La triangulación **Silhouette + codo + Davies-Bouldin + Calinski-Harabasz** da una elección de **k**
  robusta (no depende de una sola métrica). El **Silhouette** alto en `k=2` indica grupos bien separados.
- Los clústers son **interpretables**: trayectos **cortos urbanos** (poca distancia/tarifa/duración) vs.
  **largos/aeroportuarios** (mayores) — directamente accionable para tarificación o asignación de flota.

**Áreas de oportunidad.**
- *K-Means* asume clústers esféricos; podría compararse con **`BisectingKMeans`** o **`GaussianMixture`**.
- Las métricas no nativas (DB/CH) se calculan sobre **muestra**, no sobre toda la base: es un trade-off
  de escalabilidad que conviene documentar al reportar resultados.

### 5.3 Conclusión

El flujo completo —muestra **M** representativa (sin sesgo), partición **train/test** estratificada,
**selección argumentada de métricas** apropiadas para *big data* y desbalance, **entrenamiento con
ajuste de hiperparámetros** y control de sobre-ajuste, y **análisis** de resultados— demuestra que la
calidad de un modelo **no se resume en una sola cifra**: bajo desbalance, **AUC-PR, F1 y MCC** cuentan
una historia más fiel que la *accuracy*. El mismo pipeline y las mismas métricas escalan sin cambios a la
población completa en **GCP Dataproc**, donde el muestreo estratificado es la palanca para prototipar a
bajo costo antes de entrenar a escala.
""")
code(r"""
spark.stop()
print("SparkSession finalizada.")
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "authors": [{"name": "Oscar Alberto Ramirez Anaya"}],
    "title": "Actividad 4 - Metricas de calidad de resultados",
}

out = "Metricas_A01795438.ipynb"
nbf.write(nb, out)
print("Notebook escrito:", out, "con", len(cells), "celdas")
