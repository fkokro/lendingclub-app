import pandas as pd
import numpy as np

EMP_LENGTH_MAP = {
    '< 1 year': 0,
    '1 year': 1,
    '2 years': 2,
    '3 years': 3,
    '4 years': 4,
    '5 years': 5,
    '6 years': 6,
    '7 years': 7,
    '8 years': 8,
    '9 years': 9,
    '10+ years': 10
}

LEAKAGE_COLS = ["id", "member_id", "installment", "last_pymnt_amnt"]

def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw LendingClub rows into model-ready columns."""
    df = df.copy()
    # int_rate and revol_util: strip "%" and convert to float
    df["int_rate"] = df["int_rate"].str.rstrip("%").astype(float)
    df["revol_util"] = df["revol_util"].str.rstrip("%").astype(float)
    # term: pull out 36 / 60 as int
    df["term"] = df["term"].str.extract(r"(\d+)").astype(int)
    # emp_length: map, add emp_length_missing flag, fill -1
    df["emp_length"] = df["emp_length"].map(EMP_LENGTH_MAP)
    df["emp_length_missing"] = df["emp_length"].isna().astype(int)
    df["emp_length"] = df["emp_length"].fillna(-1).astype(int)
    # sub_grade: ordinal encode A1=1 ... G5=35
    grades = [f"{g}{n}" for g in "ABCDEFG" for n in range(1, 6)]
    df["sub_grade"] = df["sub_grade"].map({sg: i + 1 for i, sg in enumerate(grades)})
    # annual_inc: log1p
    df["annual_inc"] = np.log1p(df["annual_inc"])
    # drop leakage columns and "grade" (errors="ignore")
    DROP_COLS = ["id", "member_id", "installment", "last_pymnt_amnt", "grade", "loan_status"]
    df = df.drop(columns=DROP_COLS, errors="ignore")
    return df

def make_target(df: pd.DataFrame) -> pd.Series:
    # 1 if loan_status == "Charged Off", else 0
    return (df["loan_status"] == "Charged Off").astype(int)