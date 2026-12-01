import os
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config
from botocore.exceptions import ClientError, NoCredentialsError
from dotenv import load_dotenv
from sklearn.model_selection import GroupShuffleSplit

from cols import cols


def read_data():
    load_dotenv(Path(__file__).with_name(".env"))
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )

    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
    except NoCredentialsError:
        raise RuntimeError("Укажите ключи S3 в .env или в окружении") from None
    except ClientError as err:
        code = err.response["Error"]["Code"]
        raise RuntimeError(f"Не удалось прочитать s3://{bucket}/{key} ({code})") from None

    with obj["Body"] as body:
        return pd.read_csv(body, usecols=["listing_id", "snapshot_date", "price", *cols])


def split_data(df):
    df = df.drop_duplicates()
    df = df.loc[df["price"].gt(0) & np.isfinite(df["price"])]
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    idx_tr, idx_te = next(split.split(df, groups=df["listing_id"]))
    return df.iloc[idx_tr], df.iloc[idx_te]
