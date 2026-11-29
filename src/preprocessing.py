"""
Preprocessing utilities for the BRFSS diabetes fairness project.
"""

import pandas as pd


def age_bin(age_code):
    """Group BRFSS ordinal age codes into three age categories."""
    if age_code <= 4:
        return "18-39"
    elif age_code <= 9:
        return "40-64"
    else:
        return "65+"


def add_demographic_groups(df):
    """
    Add age-group and sex-group columns for fairness analysis.

    Expects the BRFSS Age and Sex columns to use the original
    coded values.
    """
    df = df.copy()

    df["age_group"] = df["Age"].apply(age_bin)

    df["sex_group"] = df["Sex"].map({
        0: "Male",
        1: "Female"
    })

    return df
