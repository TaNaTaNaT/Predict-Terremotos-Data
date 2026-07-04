from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when

BUCKET = "sismos-datalake-bigdata-2025"
GOLD_PATH = f"s3://{BUCKET}/gold/"
EDA_BASE_PATH = f"s3://{BUCKET}/analytics/eda/"

def main():
    spark = (
        SparkSession.builder
        .appName("EDA_Sismos_Visuales")
        .getOrCreate()
    )

    print(f"Leyendo GOLD desde: {GOLD_PATH}")
    df = spark.read.parquet(GOLD_PATH)

    df.printSchema()

    # Aseguramos columna is_fuerte
    df = df.withColumn(
        "is_fuerte",
        when(col("Magnitude") >= 6.0, 1).otherwise(0)
    )

    # 1) Guardar Magnitude para histograma
    df_mag = df.select("Magnitude").dropna()
    df_mag.write.mode("overwrite").option("header", "true").csv(
        EDA_BASE_PATH + "magnitude"
    )

    # 2) Guardar Depth para histograma
    if "Depth" in df.columns:
        df_depth = df.select("Depth").dropna()
        df_depth.write.mode("overwrite").option("header", "true").csv(
            EDA_BASE_PATH + "depth"
        )

    # 3) Conteo de sismos fuertes vs no fuertes (para barras)
    df_label_count = (
        df.groupBy("is_fuerte")
        .count()
        .orderBy("is_fuerte")
    )
    df_label_count.write.mode("overwrite").option("header", "true").csv(
        EDA_BASE_PATH + "is_fuerte_count"
    )

    print("EDA para visualizaciones completado. Resultados en:", EDA_BASE_PATH)

    spark.stop()

if __name__ == "__main__":
    main()

