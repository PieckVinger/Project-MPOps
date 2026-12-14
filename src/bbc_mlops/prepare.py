"""Stage 2: Clean BBC articles, apply lemma/stem preprocessing, and create stratified split."""

from __future__ import annotations

import re
from pathlib import Path

import hydra
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split

from bbc_mlops.tracking import save_resolved_config

# Negation/context words preserved in the starter scripts (Main_ML.py / Main_DL.py)
KEPT_STOPWORDS = {
    "my", "haven't", "aren't", "can", "no", "why", "through", "herself", "she",
    "he", "himself", "you", "you're", "myself", "not", "here", "some", "do",
    "does", "did", "will", "don't", "doesn't", "didn't", "won't", "should",
    "should've", "couldn't", "mightn't", "mustn't", "shouldn't", "hadn't",
    "wasn't", "wouldn't",
}


def ensure_nltk_data() -> None:
    """Download required NLTK corpora only if missing (keeps clean-clone repro working)."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def build_stopword_set(keep_negation_stopwords: bool) -> set[str]:
    """Return the English stopword set, optionally keeping negation/context words."""
    ensure_nltk_data()
    words = set(stopwords.words("english"))
    if keep_negation_stopwords:
        words -= KEPT_STOPWORDS
    return words


def clean_text(
    text: str,
    stop_words: set[str],
    method: str = "lemma",
    lowercase: bool = True,
    remove_urls: bool = True,
    min_word_len: int = 2,
    lemmatizer: WordNetLemmatizer | None = None,
    stemmer: SnowballStemmer | None = None,
) -> str:
    """Clean, tokenize, remove stopwords, and lemmatize or stem a single document."""
    value = str(text).strip().replace("\n", " ").replace("\r", " ")
    if lowercase:
        value = value.lower()
    if remove_urls:
        value = re.sub(r"http\S+|www\.\S+", " ", value)
    value = re.sub(r"[^a-zA-Z\s]", " ", value)

    tokens = [w for w in value.split() if len(w) >= min_word_len and w not in stop_words]

    if method == "lemma":
        lem = lemmatizer or WordNetLemmatizer()
        tokens = [lem.lemmatize(w) for w in tokens]
    elif method == "stem":
        stm = stemmer or SnowballStemmer("english")
        tokens = [stm.stem(w) for w in tokens]
    else:
        raise ValueError(f"Unsupported preprocessing method: {method!r}")

    return " ".join(tokens)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    raw_path = Path(cfg.data.raw_path)
    out_dir = Path(cfg.data.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    text_col = cfg.data.text_col
    label_col = cfg.data.label_col

    df[text_col] = df[text_col].fillna("").astype(str)
    df[label_col] = df[label_col].astype(str).str.strip().str.lower()

    stop_words = build_stopword_set(cfg.preprocessing.keep_negation_stopwords)
    lemmatizer = WordNetLemmatizer()
    stemmer = SnowballStemmer("english")

    df["clean_text"] = df[text_col].apply(
        lambda t: clean_text(
            t,
            stop_words=stop_words,
            method=cfg.preprocessing.method,
            lowercase=cfg.preprocessing.lowercase,
            remove_urls=cfg.preprocessing.remove_urls,
            min_word_len=cfg.preprocessing.min_word_len,
            lemmatizer=lemmatizer,
            stemmer=stemmer,
        )
    )

    train_df, test_df = train_test_split(
        df[[label_col, text_col, "clean_text"]],
        test_size=cfg.data.test_size,
        random_state=cfg.seed,
        stratify=df[label_col],
    )

    train_df.to_csv(out_dir / "train.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)
    save_resolved_config(cfg, out_dir / "prepare_config.yaml")

    print(
        f"[PREPARE] method={cfg.preprocessing.method} | "
        f"train={len(train_df)} | test={len(test_df)} | saved to {out_dir}"
    )


if __name__ == "__main__":
    main()