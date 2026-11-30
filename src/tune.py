"""Validation-set grid search for any model in src/models/ (never touches TEST).

    python -m src.tune logreg            # full train set
    python -m src.tune knn --subsample 10000

Writes results/val_<name>.csv (every config, for the report appendix)
and prints the best config by validation macro-F1.
C: fold this into run.py whenever you like.
"""
import argparse
import importlib
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from src.data import ROOT, SEED, load_raw, load_split, make_preprocessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--subsample", type=int, default=None)
    args = ap.parse_args()

    mod = importlib.import_module(f"src.models.{args.model}")
    df = load_raw()
    X_tr, y_tr = load_split(df, "train")
    X_va, y_va = load_split(df, "val")
    if args.subsample:
        X_tr = X_tr.sample(args.subsample, random_state=SEED)
        y_tr = y_tr.loc[X_tr.index]

    rows = []
    for p in ParameterGrid(mod.PARAM_GRID):
        t = time.time()
        pipe = Pipeline([("prep", make_preprocessor(df)), ("clf", mod.make_model(**p))])
        pipe.fit(X_tr, y_tr)
        yh_tr, yh_va = pipe.predict(X_tr), pipe.predict(X_va)
        rows.append({**{k: str(v) for k, v in p.items()},
                     "train_f1": f1_score(y_tr, yh_tr, average="macro"),
                     "val_f1": f1_score(y_va, yh_va, average="macro"),
                     "val_acc": accuracy_score(y_va, yh_va),
                     "val_recall_<30": recall_score(y_va, yh_va, labels=["<30"], average="macro"),
                     "sec": time.time() - t})
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()})

    res = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
    out = ROOT / "results" / f"val_{mod.NAME}.csv"
    out.parent.mkdir(exist_ok=True)
    res.to_csv(out, index=False)
    print(f"\nBEST ({out.name}):\n{res.head(1).T}")


if __name__ == "__main__":
    main()