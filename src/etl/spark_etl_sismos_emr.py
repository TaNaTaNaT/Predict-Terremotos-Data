from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, to_timestamp
from pyspark.sql.types import DoubleType

# ENTORNO AWS
AWS_REGION = "us-east-1"  # región del cluster EMR
S3_BUCKET = "sismos-datalake-bigdata-2025"  # bucket
LANDING_PREFIX = "landing/"
SILVER_PREFIX = "silver/"
GOLD_PREFIX = "gold/"

LANDING_PATH = f"s3://{S3_BUCKET}/{LANDING_PREFIX}"
SILVER_PATH = f"s3://{S3_BUCKET}/{SILVER_PREFIX}"
GOLD_PATH = f"s3://{S3_BUCKET}/{GOLD_PREFIX}"


def main():
    spark = (
        SparkSession.builder
        .appName("SismosETL-EMR")
        .getOrCreate()
    )

    print(f"Leyendo datos desde landing: {LANDING_PATH}")

    # Se leen todos los CSV de landing
    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(LANDING_PATH)
    )

    print("Esquema detectado en landing:")
    df.printSchema()

    # Renombrar Date(UTC) → Date_UTC
    if "Date(UTC)" in df.columns:
        df = df.withColumnRenamed("Date(UTC)", "Date_UTC")

    # Cast numéricos
    columnas_numericas = ["Latitude", "Longitude", "Depth", "Magnitude"]
    for c in columnas_numericas:
        if c in df.columns:
            df = df.withColumn(c, col(c).cast(DoubleType()))

    # Fecha a timestamp 
    if "Date_UTC" in df.columns:
        df = df.withColumn("Date_UTC", to_timestamp(col("Date_UTC")))

    # Capa SILVER: quitamos filas sin Magnitude o coordenadas
    columnas_requeridas = [c for c in ["Latitude", "Longitude", "Magnitude"] if c in df.columns]
    if columnas_requeridas:
        df_silver = df.dropna(subset=columnas_requeridas)
    else:
        df_silver = df

    print("Guardando capa SILVER en Parquet:")
    df_silver.write.mode("overwrite").parquet(SILVER_PATH)

    # Capa GOLD: categorizamos sismos por magnitud
    if "Magnitude" in df_silver.columns:
        df_gold = (
            df_silver
            .withColumn(
                "categoria_magnitud",
                when(col("Magnitude") >= 6.0, "fuerte")
                .when(col("Magnitude") >= 4.5, "moderado")
                .otherwise("leve")
            )
        )
    else:
        df_gold = df_silver

    print("Guardando capa GOLD en Parquet:")
    df_gold.write.mode("overwrite").parquet(GOLD_PATH)

    print("ETL completado en EMR. SILVER y GOLD generados.")
    spark.stop()


if __name__ == "__main__":
    main()

