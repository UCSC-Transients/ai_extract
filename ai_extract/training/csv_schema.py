"""
Normalize legacy CSV column names to Stage A schema.

input_params: blue_image, red_image, center_y, seeing_arcsec
labels: ... center_b, center_r, seeing_arcsec, gal_width_pix (optional)
"""
from __future__ import annotations

import pandas as pd


def normalize_input_params_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "center_y" not in df.columns and "center" in df.columns:
        df = df.rename(columns={"center": "center_y"})
    if "seeing_arcsec" not in df.columns and "width" in df.columns:
        df = df.rename(columns={"width": "seeing_arcsec"})
    return df


def normalize_labels_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "seeing_arcsec" not in df.columns and "width" in df.columns:
        df = df.rename(columns={"width": "seeing_arcsec"})
    return df
