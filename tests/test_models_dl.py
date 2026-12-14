"""Fast unit test for BiLSTM vocabulary, encoding, and forward pass."""

import torch

from bbc_mlops.models_dl import BiLSTMClassifier, build_vocab, encode_texts


def test_bilstm_forward_shape() -> None:
    texts = ["football match goal", "bank market stock"]
    vocab = build_vocab(texts, vocab_size=50)
    encoded = encode_texts(texts, vocab, max_len=10)
    assert encoded.shape == (2, 10)

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=16,
        hidden_dim=16,
        dense_dim=8,
        num_classes=5,
        dropout=0.1,
    )
    logits = model(torch.from_numpy(encoded))
    assert logits.shape == (2, 5)