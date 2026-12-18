from io import BytesIO
from unittest.mock import Mock

import pandas as pd

from data import read_data, split_data


def test_read_s3(monkeypatch, df):
    s3 = Mock()
    s3.get_object.return_value = {"Body": BytesIO(df.to_csv(index=False).encode())}
    client = Mock(return_value=s3)
    monkeypatch.setattr("data.boto3.client", client)
    monkeypatch.setattr("data.load_dotenv", lambda path: None)
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "listings.csv")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://example.com")

    res = read_data()
    pd.testing.assert_frame_equal(res[df.columns], df, check_dtype=False)
    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="listings.csv")
    assert client.call_args.kwargs["endpoint_url"] == "https://example.com"


def test_split_data(df):
    extra = df.iloc[[0]].copy()
    extra["price"] = -1
    data = pd.concat([df, df.iloc[[0]], extra], ignore_index=True)
    tr, te = split_data(data)

    assert len(tr) + len(te) == len(df)
    assert set(tr["listing_id"]).isdisjoint(te["listing_id"])
    assert set(tr["listing_id"]) | set(te["listing_id"]) == set(df["listing_id"])
    assert (tr["price"] > 0).all() and (te["price"] > 0).all()
