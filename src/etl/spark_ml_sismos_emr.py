from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, count
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.sql.utils import AnalysisException

S3_BUCKET = "sismos-datalake-bigdata-2025"
GOLD_PREFIX = "gold/"
GOLD_PATH = f"s3://{S3_BUCKET}/{GOLD_PREFIX}"
ML_OUTPUT_PREFIX = "analytics/ml_results/"
ML_OUTPUT_PATH = f"s3://{S3_BUCKET}/{ML_OUTPUT_PREFIX}"

def main():
    spark = (
        SparkSession.builder
        .appName("SismosML-EMR")
        .getOrCreate()
    )

    print("=" * 80)
    print(f"Leyendo capa GOLD desde: {GOLD_PATH}")
    print("=" * 80)

    # 1) Leer GOLD de forma segura
    try:
        df = spark.read.parquet(GOLD_PATH)
    except AnalysisException as e:
        print("ERROR: No se pudo leer la capa GOLD desde S3.")
        print(str(e))

        # guardamos un CSV con el motivo de fallo lógico
        msg_rows = [("ERROR_LECTURA_GOLD", str(e), 0.0, 0.0)]
        schema = ["modelo", "detalle", "auc", "accuracy"]
        df_result = spark.createDataFrame(msg_rows, schema=schema)
        df_result.coalesce(1).write.mode("overwrite").option("header", "true").csv(
            ML_OUTPUT_PATH + "metricas_modelos"
        )

        spark.stop()
        return

    print("Esquema de GOLD:")
    df.printSchema()

    if df.rdd.isEmpty():
        print("ERROR: La capa GOLD está vacía, no hay registros para entrenar ML.")

        msg_rows = [("ERROR_GOLD_VACIO", "La capa GOLD no contiene registros.", 0.0, 0.0)]
        schema = ["modelo", "detalle", "auc", "accuracy"]
        df_result = spark.createDataFrame(msg_rows, schema=schema)
        df_result.coalesce(1).write.mode("overwrite").option("header", "true").csv(
            ML_OUTPUT_PATH + "metricas_modelos"
        )

        spark.stop()
        return

    # 2) Verificar que existe Magnitude y columnas numéricas
    columnas_numericas = [c for c in ["Latitude", "Longitude", "Depth", "Magnitude"] if c in df.columns]

    if "Magnitude" not in df.columns:
        print("ERROR: La columna 'Magnitude' no existe en GOLD. No se puede crear la etiqueta.")

        msg_rows = [("ERROR_SIN_MAGNITUDE", "No existe columna Magnitude en GOLD.", 0.0, 0.0)]
        schema = ["modelo", "detalle", "auc", "accuracy"]
        df_result = spark.createDataFrame(msg_rows, schema=schema)
        df_result.coalesce(1).write.mode("overwrite").option("header", "true").csv(
            ML_OUTPUT_PATH + "metricas_modelos"
        )

        spark.stop()
        return

    if len(columnas_numericas) == 0:
        print("ERROR: No se encontraron columnas numéricas esperadas (Latitude, Longitude, Depth, Magnitude).")

        msg_rows = [("ERROR_SIN_FEATURES", "No hay columnas numéricas para features.", 0.0, 0.0)]
        schema = ["modelo", "detalle", "auc", "accuracy"]
        df_result = spark.createDataFrame(msg_rows, schema=schema)
        df_result.coalesce(1).write.mode("overwrite").option("header", "true").csv(
            ML_OUTPUT_PATH + "metricas_modelos"
        )

        spark.stop()
        return

    # 3) Crear etiqueta binaria: is_fuerte (1 si Magnitude >= 6.0)
    df_ml = df.withColumn(
        "label",
        when(col("Magnitude") >= 6.0, 1.0).otherwise(0.0)
    )

    # Filtrar filas con features nulos
    for c in columnas_numericas:
        df_ml = df_ml.filter(col(c).isNotNull())

    total_registros = df_ml.count()
    print(f"Total de registros después de limpieza para ML: {total_registros}")

    if total_registros == 0:
        print("ERROR: No quedan registros después de aplicar filtros para ML.")

        msg_rows = [("ERROR_SIN_REGISTROS_ML", "0 registros luego de limpieza.", 0.0, 0.0)]
        schema = ["modelo", "detalle", "auc", "accuracy"]
        df_result = spark.createDataFrame(msg_rows, schema=schema)
        df_result.coalesce(1).write.mode("overwrite").option("header", "true").csv(
            ML_OUTPUT_PATH + "metricas_modelos"
        )

        spark.stop()
        return

    # Distribución de la etiqueta
    df_label_counts = df_ml.groupBy("label").agg(count("*").alias("cantidad"))
    print("Distribución de la etiqueta 'label' (is_fuerte):")
    df_label_counts.show()

    label_counts = {row["label"]: row["cantidad"] for row in df_label_counts.collect()}
    num_clases = len(label_counts.keys())

    if num_clases < 2:
        print("ADVERTENCIA: Solo existe una clase en la etiqueta. No se puede evaluar con AUC correctamente.")
        print(f"Conteo por clase: {label_counts}")

        msg_rows = [(
            "ERROR_CLASE_UNICA",
            f"Solo hay una clase en label (conteo: {label_counts}). No se entrenan modelos.",
            0.0,
            0.0
        )]
        schema = ["modelo", "detalle", "auc", "accuracy"]
        df_result = spark.createDataFrame(msg_rows, schema=schema)
        df_result.coalesce(1).write.mode("overwrite").option("header", "true").csv(
            ML_OUTPUT_PATH + "metricas_modelos"
        )

        spark.stop()
        return

    # 4) VectorAssembler para features
    assembler = VectorAssembler(
        inputCols=columnas_numericas,
        outputCol="features_raw"
    )
    df_assembled = assembler.transform(df_ml)

    # Escalado de features
    scaler = StandardScaler(
        inputCol="features_raw",
        outputCol="features",
        withStd=True,
        withMean=False
    )
    scaler_model = scaler.fit(df_assembled)
    df_scaled = scaler_model.transform(df_assembled)

    # 5) Train/test split
    train_df, test_df = df_scaled.randomSplit([0.7, 0.3], seed=42)

    print(f"Registros de entrenamiento: {train_df.count()}, prueba: {test_df.count()}")

    if train_df.rdd.isEmpty() or test_df.rdd.isEmpty():
        print("ERROR: Train o Test quedaron vacíos tras el split. No se entrenan modelos.")

        msg_rows = [(
            "ERROR_SPLIT_VACIO",
            "Train o Test vacíos tras split.",
            0.0,
            0.0
        )]
        schema = ["modelo", "detalle", "auc", "accuracy"]
        df_result = spark.createDataFrame(msg_rows, schema=schema)
        df_result.coalesce(1).write.mode("overwrite").option("header", "true").csv(
            ML_OUTPUT_PATH + "metricas_modelos"
        )

        spark.stop()
        return

    # Evaluadores
    evaluator_auc = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )
    evaluator_acc = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="accuracy"
    )

    resultados = []

    # ==========================
    # Modelo 1: Regresión Logística
    # ==========================
    try:
        print("Entrenando Regresión Logística...")
        lr = LogisticRegression(
            featuresCol="features",
            labelCol="label",
            maxIter=50
        )
        lr_model = lr.fit(train_df)
        lr_pred = lr_model.transform(test_df)

        lr_auc = evaluator_auc.evaluate(lr_pred)
        lr_acc = evaluator_acc.evaluate(lr_pred)

        print(f"[LR] AUC: {lr_auc:.4f}, Accuracy: {lr_acc:.4f}")
        resultados.append(("LogisticRegression", "OK", float(lr_auc), float(lr_acc)))
    except Exception as e:
        print("ERROR entrenando/evaluando Regresión Logística:")
        print(str(e))
        resultados.append(("LogisticRegression", f"ERROR: {str(e)}", 0.0, 0.0))

    # ==========================
    # Modelo 2: Random Forest
    # ==========================
    try:
        print("Entrenando Random Forest...")
        rf = RandomForestClassifier(
            featuresCol="features",
            labelCol="label",
            numTrees=100,
            maxDepth=10
        )
        rf_model = rf.fit(train_df)
        rf_pred = rf_model.transform(test_df)

        rf_auc = evaluator_auc.evaluate(rf_pred)
        rf_acc = evaluator_acc.evaluate(rf_pred)

        print(f"[RF] AUC: {rf_auc:.4f}, Accuracy: {rf_acc:.4f}")
        resultados.append(("RandomForest", "OK", float(rf_auc), float(rf_acc)))
    except Exception as e:
        print("ERROR entrenando/evaluando Random Forest:")
        print(str(e))
        resultados.append(("RandomForest", f"ERROR: {str(e)}", 0.0, 0.0))

    # 6) Guardar resultados en S3
    print("\n===== RESULTADOS RESUMIDOS =====")
    for nombre, detalle, auc, acc in resultados:
        print(f"Modelo: {nombre}, Detalle: {detalle}, AUC={auc:.4f}, Accuracy={acc:.4f}")

    schema = ["modelo", "detalle", "auc", "accuracy"]
    df_resultados = spark.createDataFrame(resultados, schema=schema)

    df_resultados.coalesce(1).write.mode("overwrite").option("header", "true").csv(
        ML_OUTPUT_PATH + "metricas_modelos"
    )

    print("Resultados de métricas guardados en:", ML_OUTPUT_PATH + "metricas_modelos")
    print("=" * 80)
    print("Fin del job de ML en EMR.")
    print("=" * 80)

    spark.stop()


if __name__ == "__main__":
    main()

