"""Stage 5: Compare trained models, generate plots/word clouds, and enforce quality gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import seaborn as sns
from omegaconf import DictConfig
from sklearn.metrics import classification_report, confusion_matrix
from wordcloud import WordCloud

from bbc_mlops.tracking import configure_mlflow, data_hash, git_sha

MODEL_NAMES = ["logreg", "naive_bayes", "lstm"]


def plot_model_comparison(summary_rows: list[dict[str, Any]], out_path: Path) -> Path:
    """Create a grouped bar chart comparing accuracy and macro F1 across models."""
    df_cmp = pd.DataFrame(summary_rows)
    melted = df_cmp.melt(
        id_vars="model",
        value_vars=["accuracy", "macro_f1"],
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=melted, x="model", y="score", hue="metric", ax=ax)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Model Comparison on BBC Test Set")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_all_confusion_matrices(
    preds_by_model: dict[str, pd.DataFrame],
    labels: list[str],
    out_path: Path,
) -> Path:
    """Plot confusion matrices for all trained models side by side."""
    n = len(preds_by_model)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.8))
    if n == 1:
        axes = [axes]
    for ax, (name, df_pred) in zip(axes, preds_by_model.items()):
        cm = confusion_matrix(df_pred["y_true"], df_pred["y_pred"], labels=labels)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_wordclouds_by_class(
    train_df: pd.DataFrame,
    label_col: str,
    labels: list[str],
    max_words: int,
    seed: int,
    out_path: Path,
) -> Path:
    """Generate a grid of word clouds (one per BBC topic) from cleaned training text."""
    fig, axes = plt.subplots(1, len(labels), figsize=(4 * len(labels), 3.6))
    for ax, label in zip(axes, labels):
        corpus = " ".join(
            train_df.loc[train_df[label_col] == label, "clean_text"].fillna("").astype(str)
        )
        wc = WordCloud(
            width=400,
            height=300,
            background_color="white",
            max_words=max_words,
            random_state=seed,
        ).generate(corpus or "empty")
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(label.capitalize(), fontsize=12)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    proc_dir = Path(cfg.data.processed_dir)
    models_dir = Path(cfg.paths.models_dir)
    metrics_dir = Path(cfg.paths.metrics_dir)
    figures_dir = Path(cfg.paths.figures_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    labels = list(cfg.data.allowed_labels)
    summary_rows: list[dict[str, Any]] = []
    preds_by_model: dict[str, pd.DataFrame] = {}
    per_class_reports: dict[str, Any] = {}

    for name in MODEL_NAMES:
        m_path = metrics_dir / f"{name}.json"
        p_path = models_dir / name / "test_predictions.csv"
        if not m_path.exists() or not p_path.exists():
            continue
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        df_pred = pd.read_csv(p_path)
        preds_by_model[name] = df_pred
        summary_rows.append(
            {
                "model": name,
                "accuracy": m_data["accuracy"],
                "macro_f1": m_data["macro_f1"],
                "precision_macro": m_data["precision_macro"],
                "recall_macro": m_data["recall_macro"],
            }
        )
        per_class_reports[name] = classification_report(
            df_pred["y_true"], df_pred["y_pred"], labels=labels, output_dict=True, zero_division=0
        )

    if not summary_rows:
        print("[EVALUATE ERROR] No trained model outputs found.")
        sys.exit(1)

    best_row = max(summary_rows, key=lambda r: r["accuracy"])
    best_model = best_row["model"]
    best_acc = float(best_row["accuracy"])
    gate_threshold = float(cfg.evaluation.min_accuracy_gate)
    gate_passed = best_acc >= gate_threshold

    # Save comparison plots and word clouds
    cmp_plot = plot_model_comparison(summary_rows, figures_dir / "model_comparison.png")
    cm_grid = plot_all_confusion_matrices(
        preds_by_model, labels, figures_dir / "confusion_matrices_all.png"
    )
    train_df = pd.read_csv(proc_dir / "train.csv")
    wc_plot = plot_wordclouds_by_class(
        train_df=train_df,
        label_col=cfg.data.label_col,
        labels=labels,
        max_words=int(cfg.evaluation.wordcloud_max_words),
        seed=int(cfg.seed),
        out_path=figures_dir / "wordclouds_by_class.png",
    )

    # Save misclassified examples for the best model (great for Chapter 6 error analysis)
    test_df = pd.read_csv(proc_dir / "test.csv")
    best_preds = preds_by_model[best_model]
    err_df = pd.DataFrame(
        {
            "y_true": best_preds["y_true"],
            "y_pred": best_preds["y_pred"],
            "text_snippet": test_df[cfg.data.text_col].astype(str).str.slice(0, 180),
        }
    )
    err_df = err_df[err_df["y_true"] != err_df["y_pred"]]
    err_csv = metrics_dir / "misclassified_examples.csv"
    err_df.to_csv(err_csv, index=False)

    # Save summary JSON (used by DVC metrics)
    summary = {
        "best_model": best_model,
        "best_accuracy": best_acc,
        "best_macro_f1": float(best_row["macro_f1"]),
        "quality_gate_threshold": gate_threshold,
        "quality_gate_passed": gate_passed,
        "num_misclassified_best": int(len(err_df)),
        "models": summary_rows,
    }
    summary_path = metrics_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pd.DataFrame(summary_rows).to_csv(metrics_dir / "comparison.csv", index=False)

    # Log evaluation summary and artifacts to MLflow
    configure_mlflow(
        tracking_uri=cfg.mlflow.tracking_uri,
        fallback_uri=cfg.mlflow.fallback_uri,
        experiment_name=cfg.mlflow.experiment_name,
    )
    with mlflow.start_run(run_name="evaluate_summary"):
        mlflow.set_tags(
            {
                "stage": "evaluate",
                "git_sha": git_sha(),
                "data_hash": data_hash(cfg.data.raw_path),
                "best_model": best_model,
            }
        )
        mlflow.log_metrics(
            {
                "best_accuracy": best_acc,
                "best_macro_f1": float(best_row["macro_f1"]),
                "num_misclassified_best": float(len(err_df)),
            }
        )
        mlflow.log_artifact(str(cmp_plot), artifact_path="plots")
        mlflow.log_artifact(str(cm_grid), artifact_path="plots")
        mlflow.log_artifact(str(wc_plot), artifact_path="plots")
        mlflow.log_artifact(str(summary_path), artifact_path="metrics")
        mlflow.log_artifact(str(err_csv), artifact_path="metrics")

    print(
        f"[EVALUATE] best_model={best_model} | best_accuracy={best_acc:.4f} | "
        f"misclassified={len(err_df)} | gate_passed={gate_passed}"
    )

    if not gate_passed:
        print(f"[QUALITY GATE FAILED] {best_acc:.4f} < {gate_threshold:.4f}")
        sys.exit(1)


if __name__ == "__main__":
    main()