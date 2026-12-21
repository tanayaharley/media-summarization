import urllib.request
from pathlib import Path

import pandas as pd

PATH = Path(__file__).parent / "data" / "cnn_dailymail_test.parquet"
URL = ("https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/main/"
       "3.0.0/test-00000-of-00001.parquet")


def load_articles(n: int, seed: int = 42) -> pd.DataFrame:
    """Sample CNN/DailyMail test articles with their human-written highlights."""
    if not PATH.exists():
        PATH.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, PATH)
    return pd.read_parquet(PATH).sample(n, random_state=seed).reset_index(drop=True)
