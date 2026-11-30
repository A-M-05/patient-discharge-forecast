"""Multinomial logistic regression (owner: A)."""
import sklearn
from sklearn.linear_model import LogisticRegression

NAME = "logreg"
PARAM_GRID = {
    "C": [0.001, 0.01, 0.1, 1, 10],          # inverse regularization strength
    "reg": ["l2", "l1"],
    "class_weight": [None, "balanced"],
}

_NEW_API = tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 8)


def make_model(reg="l2", **params):
    # sklearn >= 1.8 deprecates `penalty`; l1_ratio=1 -> L1, 0 -> L2
    if _NEW_API:
        reg_kw = {"l1_ratio": 1.0 if reg == "l1" else 0.0}
    else:
        reg_kw = {"penalty": reg}
    return LogisticRegression(solver="saga", max_iter=2000, tol=1e-3,
                              random_state=178, **reg_kw, **params)
