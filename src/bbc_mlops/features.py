"""Stage 3: Build TF-IDF features from prepared train/test splits."""

from __future__ import annotations

from pathlib import Path

import hydra
import joblib
import pandas as pd
from omegaconf import DictConfig
from sklearn.feature_extraction.text import TfidfVectorizer

from bbc_mlops.tracking import save_resolved_config


def build_tfidf_features(
    train_texts: list[str],
    test_texts: list[str],
    ngram_min: int = 1,
    ngram_max: int = 2,
    norm: str = "l2",
    sublinear_tf: bool = True,
    max_features: int | None = 20000,
    min_df: int = 2,
):
    """Fit TfidfVectorizer on train_texts only and transform both train and test."""
    vectorizer = TfidfVectorizer(
        ngram_range=(ngram_min, ngram_max),
        norm=norm,
        sublinear_tf=sublinear_tf,
        max_features=max_features,
        min_df=min_df,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return vectorizer, X_train, X_test


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    proc_dir = Path(cfg.data.processed_dir)
    label_col = cfg.data.label_col

    train_df = pd.read_csv(proc_dir / "train.csv")
    test_df = pd.read_csv(proc_dir / "test.csv")

    train_texts = train_df["clean_text"].fillna("").astype(str).tolist()
    test_texts = test_df["clean_text"].fillna("").astype(str).tolist()

    vectorizer, X_train, X_test = build_tfidf_features(
        train_texts=train_texts,
        test_texts=test_texts,
        ngram_min=cfg.features.ngram_min,
        ngram_max=cfg.features.ngram_max,
        norm=cfg.features.norm,
        sublinear_tf=cfg.features.sublinear_tf,
        max_features=cfg.features.max_features,
        min_df=cfg.features.min_df,
    )

    joblib.dump(vectorizer, proc_dir / "tfidf_vectorizer.joblib")
    joblib.dump(X_train, proc_dir / "X_train_tfidf.joblib")
    joblib.dump(X_test, proc_dir / "X_test_tfidf.joblib")
    joblib.dump(train_df[label_col].tolist(), proc_dir / "y_train.joblib")
    joblib.dump(test_df[label_col].tolist(), proc_dir / "y_test.joblib")
    save_resolved_config(cfg, proc_dir / "features_config.yaml")

    print(
        f"[FEATURES] X_train={X_train.shape} | X_test={X_test.shape} | "
        f"vocab={len(vectorizer.vocabulary_)} | saved to {proc_dir}"
    )


if __name__ == "__main__":
    main()