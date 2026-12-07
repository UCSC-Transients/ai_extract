import pandas as pd

from ai_extract.training.csv_schema import normalize_input_params_df, normalize_labels_df


def test_center_alias():
    df = pd.DataFrame({"blue_image": ["a"], "red_image": ["b"], "center": [77.0], "width": [2.1]})
    out = normalize_input_params_df(df)
    assert "center_y" in out.columns
    assert out["center_y"].iloc[0] == 77.0
    assert "seeing_arcsec" in out.columns


def test_labels_width_alias():
    df = pd.DataFrame({"width": [3.0], "center_b": [80.0]})
    out = normalize_labels_df(df)
    assert "seeing_arcsec" in out.columns
