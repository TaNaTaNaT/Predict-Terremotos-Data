import time
import pandas as pd
import boto3
import yaml
from pathlib import Path
from io import StringIO

# Ruta del archivo de configuración
CONFIG_PATH = Path("config/settings.yaml")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

AWS_REGION = config["aws"]["region_name"]
S3_BUCKET = config["aws"]["s3_bucket"]
LANDING_PREFIX = config["aws"]["landing_prefix"]

BATCH_SIZE = config["streaming"]["batch_size"]
SLEEP_SECONDS = config["streaming"]["sleep_seconds"]

RAW_CSV_PATH = Path(config["data"]["local_raw_csv"])


def get_s3_client():
    """
    Crea el cliente S3 usando las credenciales configuradas
    en ~/.aws/credentials y ~/.aws/config.
    """
    return boto3.client("s3", region_name=AWS_REGION)


def simulate_stream_to_s3():
    print(f"Leyendo dataset original desde: {RAW_CSV_PATH}")
    df = pd.read_csv(RAW_CSV_PATH)

    # Mezclamos filas para simular llegada aleatoria
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    n_rows = len(df)
    print(f"Total de registros en dataset: {n_rows}")

    s3 = get_s3_client()
    batch_number = 0

    for start in range(0, n_rows, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_rows)
        batch = df.iloc[start:end]

        csv_buffer = StringIO()
        batch.to_csv(csv_buffer, index=False)
        csv_buffer.seek(0)

        object_key = f"{LANDING_PREFIX}events_batch_{batch_number:05d}.csv"

        s3.put_object(
            Bucket=S3_BUCKET,
            Key=object_key,
            Body=csv_buffer.getvalue().encode("utf-8")
        )

        print(
            f"[STREAM] Lote {batch_number} enviado "
            f"(filas {start} a {end - 1}) → s3://{S3_BUCKET}/{object_key}"
        )

        batch_number += 1
        time.sleep(SLEEP_SECONDS)

    print("Simulación de streaming hacia S3 completada.")


if __name__ == "__main__":
    simulate_stream_to_s3()
