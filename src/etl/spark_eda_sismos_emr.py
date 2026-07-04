from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, count, avg, min, max
from pyspark.sql.types import DoubleType

S3_BUCKET = "sismos-datalake-bigdata-2025"
SILVER_PREFIX = "silver/"
SILVER_PATH = f"s3://{S3_BUCKET}/{SILVER_PREFIX}"
EDA_OUTPUT_PREFIX = "analytics/eda/"
EDA_OUTPUT_PATH = f"s3://{S3_BUCKET}/{EDA_OUTPUT_PREFIX}"


def main():
    spark = (
        SparkSession.builder
        .appName("SismosEDA-EMR")
        .getOrCreate()
    )

    print(f"Leyendo capa SILVER desde: {SILVER_PATH}")
    df = spark.read.parquet(SILVER_PATH)

    print("Esquema de SILVER:")
    df.printSchema()

    # Aseguramos tipos numéricos
    for c in ["Latitude", "Longitude", "Depth", "Magnitude"]:
        if c in df.columns:
            df = df.withColumn(c, col(c).cast(DoubleType()))

    # 1) Cantidad total de registros
    total_registros = df.count()
    print(f"Total de registros en SILVER: {total_registros}")

    # 2) Estadísticas descriptivas de Magnitude y Depth
    columnas_stats = [c for c in ["Magnitude", "Depth"] if c in df.columns]
    if columnas_stats:
        print("Estadísticas descriptivas (describe) de Magnitude y Depth:")
        df.select(columnas_stats).describe().show()

        stats_expr = []
        if "Magnitude" in columnas_stats:
            stats_expr += [
                min("Magnitude").alias("min_magnitude"),
                max("Magnitude").alias("max_magnitude"),
                avg("Magnitude").alias("avg_magnitude"),
            ]
        if "Depth" in columnas_stats:
            stats_expr += [
                min("Depth").alias("min_depth"),
                max("Depth").alias("max_depth"),
                avg("Depth").alias("avg_depth"),
            ]

        df_stats = df.select(*stats_expr)
        print("Estadísticas agregadas Magnitude/Depth:")
        df_stats.show()

        # Guardamos estas stats en S3 como CSV (1 archivo)
        df_stats.coalesce(1).write.mode("overwrite").option("header", "true").csv(
            EDA_OUTPUT_PATH + "stats_magnitude_depth"
        )

    # 3) Conteo de sismos por rango de magnitud
    if "Magnitude" in df.columns:
        df_mag_bins = (
            df.withColumn(
                "rango_magnitud",
                when(col("Magnitude") < 4.0, "Menor a 4.0")
                .when(col("Magnitude") < 5.0, "4.0 - 4.9")
                .when(col("Magnitude") < 6.0, "5.0 - 5.9")
                .when(col("Magnitude") < 7.0, "6.0 - 6.9")
                .otherwise("7.0 o más")
            )
            .groupBy("rango_magnitud")
            .agg(count("*").alias("cantidad_sismos"))
            .orderBy("rango_magnitud")
        )

        print("Conteo de sismos por rango de magnitud:")
        df_mag_bins.show()

        # Guardamos conteo por rango en S3
        df_mag_bins.coalesce(1).write.mode("overwrite").option("header", "true").csv(
            EDA_OUTPUT_PATH + "conteo_por_rango_magnitud"
        )

    print("EDA completado. Resultados guardados en:", EDA_OUTPUT_PATH)

    spark.stop()


if __name__ == "__main__":
    main()
