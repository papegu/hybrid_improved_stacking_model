import pandas as pd
from pathlib import Path

files = [
    Path("./outputs/seed_0/sample_accounting.csv"),
    Path("./outputs/seed_1/sample_accounting.csv"),
    Path("./outputs/seed_2/sample_accounting.csv"),
]

dfs = []
for i, f in enumerate(files):
    if f.exists():
        df = pd.read_csv(f)
        df["seed"] = i
        dfs.append(df)

all_df = pd.concat(dfs, ignore_index=True)
summary = all_df.groupby("stage")["count"].agg(["mean","std"])
print(summary)
summary.to_csv("outputs/sample_accounting_mean_std.csv")
