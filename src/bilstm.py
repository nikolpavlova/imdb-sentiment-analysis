# Deep learning model: bidirectional LSTM in PyTorch
# LSTM keeps a memory state over the sequence (Lane et al., 2019, pp. 275-276),
# BiLSTM as in Paramesha et al. (2023, p. 30778). Embeddings are learned from the training data.
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PAD, UNK = 0, 1


class Vocab:
    def __init__(self, docs, max_size=30000, min_freq=2):
        counts = Counter(w for d in docs for w in d.split())
        words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        self.itos = ["<pad>", "<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, docs, max_len):
        X = np.zeros((len(docs), max_len), dtype=np.int64)
        for i, d in enumerate(docs):
            ids = [self.stoi.get(w, UNK) for w in d.split()][:max_len]  # first max_len tokens
            X[i, :len(ids)] = ids
        return X

    def __len__(self):
        return len(self.itos)


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden=64, dropout=0.4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden, 1)

    def forward(self, x):
        mask = (x != PAD).unsqueeze(-1).float()
        h, _ = self.lstm(self.emb(x))
        h = h * mask
        # mean + max pooling over time steps
        mean = h.sum(1) / mask.sum(1).clamp(min=1)
        mx = h.masked_fill(mask == 0, -1e4).max(1).values
        return self.out(self.drop(torch.cat([mean, mx], dim=1))).squeeze(-1)


class BiLSTMSentiment:
    """fit(texts, labels) / predict(texts), like the scikit-learn models"""

    def __init__(self, max_len=300, epochs=4, batch_size=64, lr=2e-3, seed=42, device=None, verbose=True):
        self.max_len, self.epochs, self.batch_size, self.lr = max_len, epochs, batch_size, lr
        self.seed, self.verbose = seed, verbose
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.history = []

    def fit(self, docs, y, val_docs=None, val_y=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.vocab = Vocab(docs)
        X = torch.from_numpy(self.vocab.encode(docs, self.max_len))
        Y = torch.tensor(np.asarray(y), dtype=torch.float32)
        loader = DataLoader(TensorDataset(X, Y), batch_size=self.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(self.seed))
        self.model = BiLSTMClassifier(len(self.vocab)).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.BCEWithLogitsLoss()
        best_state, best_acc = None, -1
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            t0, total = time.time(), 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(xb)
            entry = {"epoch": epoch, "train_loss": total / len(X), "seconds": time.time() - t0}
            if val_docs is not None:
                acc = float((self.predict(val_docs) == np.asarray(val_y)).mean())
                entry["val_accuracy"] = acc
                if acc > best_acc:  # keep the best epoch on validation
                    best_acc = acc
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.history.append(entry)
            if self.verbose:
                print("   ", {k: round(v, 4) if isinstance(v, float) else v for k, v in entry.items()})
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, docs):
        self.model.eval()
        X = torch.from_numpy(self.vocab.encode(docs, self.max_len))
        probs = [torch.sigmoid(self.model(X[i:i + 256].to(self.device))).cpu().numpy()
                 for i in range(0, len(X), 256)]
        return np.concatenate(probs)

    def predict(self, docs):
        return (self.predict_proba(docs) >= 0.5).astype(int)
