"""FINAL TEST RUN: the only script that touches the test split. Run it ONCE, after all tuning is done.

    python -m src.final

For every model:
  1. read the best hyperparameters chosen on VALIDATION
       logreg / trees / forest / mlp -> results/val_<name>.csv (top row by val_f1)
       knn                           -> results/tuning/knn.json (best_params)
  2. refit preprocessing + model on TRAIN+VAL
  3. evaluate once on TEST (plus a majority-class baseline)

Writes (everything the report's Section 5 needs):
  results/<name>.json            full metrics per model (src/evaluate.py format)
  results/test_summary.csv       one row per model: accuracy, macro-F1, per-class recall, train+val F1
  results/test_predictions.csv   true label + every model's prediction (for error analysis)
  results/error_overlap.csv      share of row-model's errors also made by column-model
  figures/<name>_conf.png        confusion matrix per model
  figures/test_results.png/.pdf  bar chart: test macro-F1 and <30 recall by model
"""
import argparse
import ast
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from src.data import ROOT, load_raw, load_split, make_preprocessor
from src.evaluate import LABELS, evaluate, plot_conf_matrix, save_results
from src.models import forest, knn, logreg, mlp, trees

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
METRIC_COLS = {"train_f1", "val_f1", "val_acc", "val_recall_<30", "sec"}
MODELS = [  # (display name, module)
    ("Logistic regression", logreg),
    ("kNN", knn),
    ("Decision tree", trees),
    ("Random forest", forest),
    ("MLP", mlp),
]


def _parse(v):
    """tune.py stores params as strings: '1' -> 1, 'None' -> None, '(64,)' -> (64,), 'balanced' -> 'balanced'."""
    if isinstance(v, str):
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def best_params(mod):
    if mod.NAME == "knn":
        path = RESULTS / "tuning" / "knn.json"
        if not path.exists():
            raise SystemExit(f"Missing {path.relative_to(ROOT)}: run `python -m src.models.knn` first.")
        return json.loads(path.read_text())["best_params"]
    path = RESULTS / f"val_{mod.NAME}.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path.relative_to(ROOT)}: run `python -m src.tune {mod.NAME}` first.")
    res = pd.read_csv(path, dtype=str, keep_default_na=False)  # keep "None" as text
    top = res.loc[res["val_f1"].astype(float).idxmax()]
    return {k: _parse(top[k]) for k in top.index if k not in METRIC_COLS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing final run")
    args = ap.parse_args()

    summary_path = RESULTS / "test_summary.csv"
    if summary_path.exists() and not args.force:
        raise SystemExit("A final test run already exists (results/test_summary.csv). "
                         "The test set should be used once; pass --force only if you really mean it.")

    # check every model has tuning results BEFORE touching the test set
    plan = [(disp, mod, best_params(mod)) for disp, mod in MODELS]

    df = load_raw()
    X_trva, y_trva = load_split(df, "trainval")
    X_te, y_te = load_split(df, "test")
    print(f"train+val n={len(y_trva):,}   test n={len(y_te):,}\n")

    rows, preds = [], {"y_true": y_te.to_numpy()}
    entries = [("Majority baseline", "baseline", DummyClassifier(strategy="most_frequent"), {})]
    entries += [(disp, mod.NAME, mod.make_model(**p), p) for disp, mod, p in plan]

    for disp, name, model, params in entries:
        t = time.time()
        print(f"{disp:20s} params={params}")
        pipe = Pipeline([("prep", make_preprocessor(df)), ("clf", model)]).fit(X_trva, y_trva)
        y_hat = pipe.predict(X_te)
        res = evaluate(y_te, y_hat, name, params)
        save_results(res, name)
        plot_conf_matrix(res["confusion_matrix"], LABELS, name)

        trva_f1 = f1_score(y_trva, pipe.predict(X_trva), average="macro", labels=LABELS, zero_division=0)
        pc = res["per_class"]
        rows.append({"model": disp, "accuracy": res["accuracy"], "macro_f1": res["macro_f1"],
                     "recall_NO": pc["NO"]["recall"], "recall_>30": pc[">30"]["recall"],
                     "recall_<30": pc["<30"]["recall"], "precision_<30": pc["<30"]["precision"],
                     "trainval_macro_f1": trva_f1, "params": json.dumps(params, default=str)})
        preds[disp] = y_hat
        print(f"{'':20s} test acc={res['accuracy']:.3f}  macro-F1={res['macro_f1']:.3f}  "
              f"<30 recall={pc['<30']['recall']:.3f}  ({time.time() - t:.0f}s)\n")

    summary = pd.DataFrame(rows)
    summary.to_csv(summary_path, index=False)
    pd.DataFrame(preds).to_csv(RESULTS / "test_predictions.csv", index=False)

    # error overlap: of the row model's test errors, what share does the column model also get wrong?
    names = [r["model"] for r in rows if r["model"] != "Majority baseline"]
    wrong = {n: preds[n] != preds["y_true"] for n in names}
    overlap = pd.DataFrame({b: [(wrong[a] & wrong[b]).sum() / max(wrong[a].sum(), 1) for a in names]
                            for b in names}, index=names)
    overlap.to_csv(RESULTS / "error_overlap.csv")

    # bar chart for the report
    fig, ax = plt.subplots(figsize=(7, 3))
    x = np.arange(len(summary))
    ax.bar(x - 0.2, summary.macro_f1, 0.4, label="macro-F1", color="#5b7da8")
    ax.bar(x + 0.2, summary["recall_<30"], 0.4, label="<30 recall", color="#c0504d")
    for i, (f, r) in enumerate(zip(summary.macro_f1, summary["recall_<30"])):
        ax.text(i - 0.2, f + 0.01, f"{f:.2f}", ha="center", fontsize=7)
        ax.text(i + 0.2, r + 0.01, f"{r:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, summary.model, rotation=15, fontsize=8)
    ax.set_ylabel("test score"); ax.set_ylim(0, max(0.6, summary[["macro_f1", "recall_<30"]].max().max() + 0.08))
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "test_results.png", dpi=200)
    fig.savefig(FIGURES / "test_results.pdf", metadata={"CreationDate": None})

    pd.set_option("display.width", 200)
    print("=== TEST RESULTS (paste into Section 5) ===")
    print(summary.drop(columns="params").round(3).to_string(index=False))
    print("\n=== ERROR OVERLAP: share of row model's errors also made by column model ===")
    print(overlap.round(2).to_string())


if __name__ == "__main__":
    main()
