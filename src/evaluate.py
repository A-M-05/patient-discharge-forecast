"""
Contains functions utilized to evaluate and save true data of a given model.

(owner: B)
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support

LABELS = ["NO", ">30", "<30"]

def evaluate(y_true, y_pred, model_name, best_params) -> dict:
    """
    Computes metrics of true values and predictions. Returns dictionary containing evaluation data.
    y_true : list
    y_pred : list
    model_name : str
    best_params : dict  # check with Ian on datatype
    """
    cm = (confusion_matrix(y_true, y_pred, labels=LABELS)).tolist()
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    macro_f1 = sum(f1) / len(f1)
    per_class = {}
    for index, label in enumerate(LABELS):
        per_class[label] = {
            "precision" : float(precision[index]),
            "recall" : float(recall[index]),
            "f1" : float(f1[index]),
            "support" : int(support[index])
        }
    
    return {
        "model" : model_name,
        "best_params" : best_params,
        "labels" : LABELS,
        "accuracy" : float(accuracy),
        "macro_f1" : float(macro_f1),
        "per_class": per_class,
        "confusion_matrix": cm
    }

def save_results(data, model_name) -> None:
    """
    Saves a json file in the results folder given the data and name of the model.
    data : dictionary
    model_name : str
    """
    cur_dir = Path(__file__).resolve().parent.parent
    file_path = Path(f"{cur_dir}/results/{model_name}.json")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

def plot_conf_matrix(cm, labels, model_name) -> None:
    """
    Given a confusion matrix, from evaluate(), draw a heatmap of the matrix. Saves heatmap in '../figures/model_name_conf.png'
    cm : 2D list
    labels : list
    model_name : str
    """
    counts = np.asarray(cm, dtype=float)
    row_totals = counts.sum(axis=1, keepdims=True)
    percents = np.divide(counts, row_totals, out=np.zeros_like(counts), where=row_totals != 0)

    fig, ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(percents, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    tick_positions = np.arange(len(labels))
    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(model_name)

    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            pct_val = percents[i,j]
            count_val = int(counts[i,j])
            if pct_val > 0.5:
                text_color = "white"
            else:
                text_color = "black"
            ax.text(
                j,i,
                f"{count_val}\n({pct_val:.1%})",
                ha="center",
                va="center",
                color=text_color
            )
    fig.tight_layout()

    fig_path = Path(__file__).resolve().parent.parent/"figures"/f"{model_name}_conf.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
