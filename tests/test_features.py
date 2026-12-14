"""Unit tests for TF-IDF feature extraction."""

from bbc_mlops.features import build_tfidf_features


def test_tfidf_shapes_and_no_leakage() -> None:
    train_texts = [
        "football match goal win",
        "stock market bank profit",
        "football player team score",
        "company stock revenue profit",
    ]
    test_texts = ["football goal unseenwordxyz"]

    vec, X_train, X_test = build_tfidf_features(
        train_texts, test_texts, ngram_min=1, ngram_max=2, min_df=1
    )
    assert X_train.shape[0] == 4
    assert X_test.shape[0] == 1
    assert X_train.shape[1] == X_test.shape[1]
    assert "unseenwordxyz" not in vec.vocabulary_