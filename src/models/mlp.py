"""Multilayer Perceptron (owner: D)"""
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

NAME = "mlp"
PARAM_GRID = {
    "hidden_layer_sizes": [(64,)],
    "alpha": [0.001],
    "learning_rate_init": [0.001],
    "balance_classes": [False, True],
}

class BalancedMLPClassifier(MLPClassifier):
    def fit(self, X, y, sample_weight=None):
        weights = compute_sample_weight("balanced", y)
        if sample_weight is not None:
            weights *= sample_weight
        return super().fit(X, y, sample_weight=weights)


def make_model(balance_classes=False, **params):
    model_class = BalancedMLPClassifier if balance_classes else MLPClassifier
    return model_class(random_state=178, **params)