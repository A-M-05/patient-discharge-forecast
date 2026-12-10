"""Random forest (owner: C). Tuned on VALIDATION macro-F1 via: python -m src.tune forest"""
from sklearn.ensemble import RandomForestClassifier

NAME = "forest"
# Grid centered on the region the exploratory runs pointed to (depth ~8, leaf ~34)
PARAM_GRID = {
    "max_depth": [8, 15, None],
    "min_samples_leaf": [1, 10, 34, 100],
    "class_weight": [None, "balanced"],
}


def make_model(**params):
    return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=178, **params)
