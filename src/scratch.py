import pandas as pd
from src.preprocess import clean, make_target

raw = pd.read_csv("data/loans.csv")
X = clean(raw)
y = make_target(raw)

print(X.shape, y.shape)          # expect (38770, 20) (38770,)
print(y.mean().round(3))         # expect 0.145
print(X.dtypes.value_counts())   # only home_ownership, verification_status, purpose should be object
print(X.isna().sum()[X.isna().sum() > 0])  # expect only revol_util: 50
print("loan_status" in X.columns)