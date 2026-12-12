"""Count training records exposed to future account-pool membership."""
import argparse
from pathlib import Path

import pandas as pd


def overlap(frame, train_end=281):
    def accounts(rows):
        return set(rows.nameOrig) | set(rows.nameDest)

    fraud = frame[frame.isFraud.eq(1)]
    future_only = accounts(fraud[fraud.step > train_end]) - accounts(fraud[fraud.step <= train_end])
    train = frame[frame.step <= train_end]
    touched = train[train.nameOrig.isin(future_only) | train.nameDest.isin(future_only)]
    return len(accounts(touched) & future_only), len(touched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_parquet(args.data, columns=["step", "nameOrig", "nameDest", "isFraud"])
    accounts, rows = overlap(frame)
    print(f"Accounts with first fraud after training: {accounts:,} | Exposed training rows: {rows:,}")
