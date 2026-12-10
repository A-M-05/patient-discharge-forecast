"""Decision tree (owner: C). Tuned on VALIDATION macro-F1 via: python -m src.tune trees"""
from sklearn.tree import DecisionTreeClassifier

NAME = "trees"
# Grid centered on the region the exploratory runs pointed to (depth ~5, leaf ~150)
PARAM_GRID = {
    "max_depth": [3, 5, 8, 12, None],
    "min_samples_leaf": [1, 30, 100, 155, 300],
    "class_weight": [None, "balanced"],
}


def make_model(**params):
    return DecisionTreeClassifier(random_state=178, **params)
