"""Stage 4: Train a classifier (logreg, naive_bayes, or lstm) and log to MLflow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import hydra
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import seaborn as sns
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB

from bbc_mlops.models_dl import train_bilstm
from bbc_mlops.tracking import (
    configure_mlflow,
    data_hash,
    flatten,
    git_sha,
    save_resolved_config,
)


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    """Compute standard multi-class classification metrics."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro")), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro")), 4),
    }


def save_confusion_matrix_plot(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    title: str,
    out_path: Path,
) -> Path:
    """Render and save a confusion matrix PNG."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    config_dict: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    model_name: str = cfg.model.name
    model_type: str = cfg.model.type
    labels: list[str] = list(cfg.data.allowed_labels)

    proc_dir = Path(cfg.data.processed_dir)
    model_dir = Path(cfg.paths.models_dir) / model_name
    metrics_dir = Path(cfg.paths.metrics_dir)
    figures_dir = Path(cfg.paths.figures_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    configure_mlflow(
        tracking_uri=cfg.mlflow.tracking_uri,
        fallback_uri=cfg.mlflow.fallback_uri,
        experiment_name=cfg.mlflow.experiment_name,
    )

    run_name = f"{model_name}_{cfg.preprocessing.name}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(flatten(config_dict))
        mlflow.set_tags(
            {
                "git_sha": git_sha(),
                "data_hash": data_hash(cfg.data.raw_path),
                "model_name": model_name,
                "preprocessing": cfg.preprocessing.name,
            }
        )

        if model_type == "classical":
            X_train = joblib.load(proc_dir / "X_train_tfidf.joblib")
            X_test = joblib.load(proc_dir / "X_test_tfidf.joblib")
            y_train: list[str] = joblib.load(proc_dir / "y_train.joblib")
            y_test: list[str] = joblib.load(proc_dir / "y_test.joblib")

            if model_name == "logreg":
                clf = LogisticRegression(
                    C=float(cfg.model.C),
                    max_iter=int(cfg.model.max_iter),
                    solver=str(cfg.model.solver),
                    random_state=int(cfg.seed),
                )
            elif model_name == "naive_bayes":
                clf = MultinomialNB(
                    alpha=float(cfg.model.alpha),
                    fit_prior=bool(cfg.model.fit_prior),
                )
            else:
                raise ValueError(f"Unknown classical model: {model_name}")

            cv = StratifiedKFold(
                n_splits=int(cfg.model.cv_folds), shuffle=True, random_state=int(cfg.seed)
            )
            cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="accuracy")

            clf.fit(X_train, y_train)
            y_pred = list(clf.predict(X_test))

            metrics = compute_metrics(y_test, y_pred)
            metrics["cv_accuracy_mean"] = round(float(cv_scores.mean()), 4)
            metrics["cv_accuracy_std"] = round(float(cv_scores.std()), 4)

            model_path = model_dir / "model.joblib"
            joblib.dump(clf, model_path)
            mlflow.sklearn.log_model(clf, artifact_path="model")

        elif model_type == "dl" and model_name == "lstm":
            train_df = pd.read_csv(proc_dir / "train.csv")
            test_df = pd.read_csv(proc_dir / "test.csv")
            label_col = cfg.data.label_col

            y_train = train_df[label_col].astype(str).tolist()
            y_test = test_df[label_col].astype(str).tolist()
            train_texts = train_df["clean_text"].fillna("").astype(str).tolist()
            test_texts = test_df["clean_text"].fillna("").astype(str).tolist()

            _, bundle, y_pred, extra_metrics = train_bilstm(
                train_texts=train_texts,
                train_labels=y_train,
                test_texts=test_texts,
                label_names=labels,
                params=config_dict["model"],
                seed=int(cfg.seed),
            )
            metrics = compute_metrics(y_test, y_pred)
            metrics.update(extra_metrics)

            model_path = model_dir / "model.pt"
            torch.save(bundle, model_path)
            mlflow.log_artifact(str(model_path), artifact_path="model")

        else:
            raise ValueError(f"Unsupported model config: name={model_name}, type={model_type}")

        # Save predictions, resolved Hydra config, metrics JSON, and confusion matrix
        preds_path = model_dir / "test_predictions.csv"
        pd.DataFrame({"y_true": y_test, "y_pred": y_pred}).to_csv(preds_path, index=False)

        cfg_out = save_resolved_config(cfg, model_dir / "train_config.yaml")

        metrics_path = metrics_dir / f"{model_name}.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        cm_path = save_confusion_matrix_plot(
            y_true=y_test,
            y_pred=y_pred,
            labels=labels,
            title=f"Confusion Matrix - {model_name}",
            out_path=figures_dir / f"cm_{model_name}.png",
        )

        # Log metrics and artifacts to MLflow
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(cfg_out), artifact_path="config")
        mlflow.log_artifact(str(cm_path), artifact_path="plots")

    print(f"[TRAIN:{model_name}] {metrics}")


if __name__ == "__main__":
    main()