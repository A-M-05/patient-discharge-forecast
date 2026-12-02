"""
kNN Model tuning for readmission task.

Run using:
python -m src.models.knn.

Be in this directory before running.
cd patient-discharge-forcast

SEED: 178
Subsample Size: 10000 (10k)

(owner: B)
"""

import json
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import ParameterGrid
from pathlib import Path
from src.data import make_preprocessor, load_raw, load_split
from src.evaluate import LABELS

NAME = "knn"
PARAM_GRID = {
    "n_neighbors" : [1,5,15,51,101],
    "weights" : ["uniform", "distance"]
}

def make_model(**params):
    """
    Builds a KNeighbor Classifier.
    """
    return KNeighborsClassifier(**params)

def save_tuning_data(data, model_name) -> None:
    """
    Writes given data to "results/tuning" with the model name.
    data : dict
    model_name : str
    """
    cur_dir = Path(__file__).parent.parent.parent
    file_path = Path(f"{cur_dir}/results/tuning/{model_name}.json")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

def tune_loop(df, X_train, y_train, X_val, y_val) -> tuple[dict, float]:
    """
    Fits each grid combination on a seeded 10k subsample. Current seed is at 178.
    Scores based on macro-F1, saves record, and returns the best record.
    df : DataFrame
    X_train : DataFrame
    y_train : Series
    X_val : DataFrame
    y_val : Series
    -- Returns tuple --
    best_params : dict
    best_score : float
    """

    np_rng = np.random.default_rng(178)
    sub_idx = np_rng.choice(len(X_train), size=10000, replace=False)
    X_sub, y_sub = X_train.iloc[sub_idx], y_train.iloc[sub_idx]

    results = []
    for parameters in ParameterGrid(PARAM_GRID):
        pipe = Pipeline([("prep", make_preprocessor(df)), ("clf", make_model(**parameters))])
        pipe.fit(X_sub, y_sub)
        y_pred = pipe.predict(X_val)
        score = f1_score(y_true=y_val, y_pred=y_pred, average="macro", zero_division=0, labels=LABELS)
        results.append({"params" : parameters, "val_macro_f1" : float(score)})

    best_entry = max(results, key=lambda x: x["val_macro_f1"])
    best_params = best_entry["params"]
    best_score = best_entry["val_macro_f1"]
    tuning_record = {
        "model" : NAME,
        "metric" : "val_macro_f1",
        "subsample_size" : 10000,
        "seed" : 178,
        "param_grid" : PARAM_GRID,
        "results" : results,
        "best_params" : best_params,
        "best_score" : best_score
    }
    save_tuning_data(tuning_record, NAME)
    return best_params, best_score

if __name__ == "__main__":
    df = load_raw()
    X_train, y_train = load_split(df, "train")
    X_val, y_val = load_split(df, "val")
    best_params, best_score = tune_loop(df, X_train, y_train, X_val, y_val)
    print(best_params, best_score)
