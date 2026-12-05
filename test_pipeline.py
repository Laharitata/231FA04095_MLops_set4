import pandas as pd

def test_dataset():

    df = pd.read_csv("set4_air_quality.csv")

    assert df.shape[0] > 0

    assert "air_quality" in df.columns


def test_target_values():

    df = pd.read_csv("set4_air_quality.csv")

    assert set(df["air_quality"].unique()) == {
        "good", "moderate", "poor"
    }