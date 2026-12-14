"""PyTorch Bidirectional LSTM classifier for BBC news articles."""

from __future__ import annotations

import copy
import random
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


def set_all_seeds(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_vocab(texts: list[str], vocab_size: int) -> dict[str, int]:
    """Build word-to-index mapping (0=<PAD>, 1=<UNK>) from training texts only."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(str(text).split())
    most_common = counts.most_common(max(1, vocab_size - 2))
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for idx, (word, _) in enumerate(most_common, start=2):
        word2idx[word] = idx
    return word2idx


def encode_texts(texts: list[str], word2idx: dict[str, int], max_len: int) -> np.ndarray:
    """Convert texts into fixed-length padded integer token sequences."""
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    unk = word2idx["<UNK>"]
    for i, text in enumerate(texts):
        tokens = str(text).split()[:max_len]
        for j, tok in enumerate(tokens):
            arr[i, j] = word2idx.get(tok, unk)
    return arr


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM with masked mean/max pooling for text classification."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        dense_dim: int,
        num_classes: int,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, dense_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != 0).unsqueeze(-1).float()  # (B, L, 1)
        emb = self.emb_dropout(self.embedding(x))
        out, _ = self.lstm(emb)  # (B, L, 2*H)

        # Masked mean pooling + masked max pooling
        lengths = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = (out * mask).sum(dim=1) / lengths
        masked_out = out.masked_fill(mask == 0, -1e9)
        max_pool = masked_out.max(dim=1).values
        # Fallback if a sequence is completely empty
        empty_rows = (mask.sum(dim=1).squeeze(-1) == 0)
        if empty_rows.any():
            max_pool[empty_rows] = 0.0

        features = torch.cat([mean_pool, max_pool], dim=1)
        return self.head(features)


def train_bilstm(
    train_texts: list[str],
    train_labels: list[str],
    test_texts: list[str],
    label_names: list[str],
    params: dict[str, Any],
    seed: int = 42,
) -> tuple[BiLSTMClassifier, dict[str, Any], list[str], dict[str, float]]:
    """Train BiLSTM with an internal validation split and early stopping."""
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    label2idx = {lbl: i for i, lbl in enumerate(label_names)}
    y_all = np.array([label2idx[lbl] for lbl in train_labels], dtype=np.int64)

    # Internal train/val split (never leaks test set into early stopping)
    tr_texts, val_texts, y_tr, y_val = train_test_split(
        train_texts,
        y_all,
        test_size=0.15,
        random_state=seed,
        stratify=y_all,
    )

    word2idx = build_vocab(tr_texts, vocab_size=int(params["vocab_size"]))
    max_len = int(params["max_len"])

    X_tr = encode_texts(tr_texts, word2idx, max_len)
    X_val = encode_texts(val_texts, word2idx, max_len)
    X_te = encode_texts(test_texts, word2idx, max_len)

    batch_size = int(params["batch_size"])
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )

    model = BiLSTMClassifier(
        vocab_size=len(word2idx),
        embed_dim=int(params["embed_dim"]),
        hidden_dim=int(params["hidden_dim"]),
        dense_dim=int(params["dense_dim"]),
        num_classes=len(label_names),
        dropout=float(params["dropout"]),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(params["lr"]))

    epochs = int(params["epochs"])
    patience = int(params["patience"])
    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(by)
        avg_loss = total_loss / len(y_tr)

        model.eval()
        correct = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                preds = model(bx).argmax(dim=1)
                correct += int((preds == by).sum().item())
        val_acc = correct / len(y_val)
        history["train_loss"].append(round(avg_loss, 4))
        history["val_acc"].append(round(val_acc, 4))
        print(f"  [LSTM] Epoch {epoch:02d}/{epochs} | train_loss={avg_loss:.4f} | val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  [LSTM] Early stopping triggered at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    model.eval()

    # Predict on test set in batches
    te_loader = DataLoader(TensorDataset(torch.from_numpy(X_te)), batch_size=batch_size)
    pred_indices: list[int] = []
    with torch.no_grad():
        for (bx,) in te_loader:
            bx = bx.to(device)
            pred_indices.extend(model(bx).argmax(dim=1).cpu().tolist())

    y_pred = [label_names[i] for i in pred_indices]
    bundle = {
        "state_dict": best_state,
        "word2idx": word2idx,
        "label_names": label_names,
        "params": params,
        "history": history,
    }
    extra_metrics = {
        "best_val_accuracy": round(float(best_val_acc), 4),
        "epochs_trained": float(len(history["train_loss"])),
    }
    return model, bundle, y_pred, extra_metrics