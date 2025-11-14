"""
Sentiment Classification Project

Implements:
- DatasetManager: loads SST, builds vocabulary, and creates iterators
- RNNClassifier, LSTMClassifier, AttentionClassifier: selectable architectures
- ModelFactory: returns model based on a model name
- Trainer: full training, validation, and testing loops with plotting
"""

import os
from typing import List, Tuple, Optional

import torch
from torch import nn, optim
import torch.nn.functional as F
from torchtext import data, datasets
import matplotlib.pyplot as plt


# Select GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===============================
# Dataset Management
# ===============================
class DatasetManager:
    """
    Loads SST dataset, builds vocabulary, and creates iterators.
    """

    def __init__(self, batch_size: int = 32, lower: bool = True):
        self.TEXT = data.Field(sequential=True, batch_first=True, lower=lower)
        self.LABEL = data.LabelField()

        self.batch_size = batch_size

        self.train_data = None
        self.val_data = None
        self.test_data = None

    def load(self):
        self.train_data, self.val_data, self.test_data = datasets.SST.splits(
            self.TEXT, self.LABEL
        )

    def build_vocab(self, min_freq: int = 1):
        self.TEXT.build_vocab(self.train_data, min_freq=min_freq)
        self.LABEL.build_vocab(self.train_data)

    def iterators(self):
        return data.BucketIterator.splits(
            (self.train_data, self.val_data, self.test_data),
            batch_size=self.batch_size,
        )

    def prepare(self):
        self.load()
        self.build_vocab()
        train_iter, val_iter, test_iter = self.iterators()

        return {
            "TEXT": self.TEXT,
            "LABEL": self.LABEL,
            "train_iter": train_iter,
            "val_iter": val_iter,
            "test_iter": test_iter,
            "train_data": self.train_data,
            "val_data": self.val_data,
            "test_data": self.test_data,
            "vocab_size": len(self.TEXT.vocab),
            "label_size": len(self.LABEL.vocab),
            "padding_idx": self.TEXT.vocab.stoi["<pad>"],
        }


# ===============================
# Models
# ===============================

class RNNClassifier(nn.Module):
    """
    Simple RNN-based classifier.
    """

    def __init__(self, vocab_size, embed_dim, hidden_dim, label_size, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, label_size)

    def forward(self, text):
        x = self.embedding(text)
        h0 = torch.zeros(1, text.size(0), self.rnn.hidden_size, device=text.device)
        out, _ = self.rnn(x, h0)
        return self.fc(out[:, -1, :])


class LSTMClassifier(nn.Module):
    """
    Stacked LSTM classifier with FC layers.
    """

    def __init__(self, vocab_size, embed_dim, hidden_dim, label_size,
                 padding_idx, num_layers=2, num_fc=2, dropout_p=0.2):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)

        self.lstm_layers = nn.ModuleList([
            nn.LSTM(embed_dim if i == 0 else hidden_dim, hidden_dim, batch_first=True)
            for i in range(num_layers)
        ])

        self.fc_layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_fc)])

        self.output = nn.Linear(hidden_dim, label_size)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, text):
        x = self.embedding(text)
        h = torch.zeros(1, text.size(0), self.lstm_layers[0].hidden_size, device=text.device)
        c = torch.zeros(1, text.size(0), self.lstm_layers[0].hidden_size, device:text.device)

        out = x
        for lstm in self.lstm_layers:
            out, (h, c) = lstm(out, (h, c))

        for fc in self.fc_layers:
            out = F.leaky_relu(fc(out))

        out = self.dropout(out)
        return self.output(out[:, -1, :])


class AttentionClassifier(nn.Module):
    """
    Multi-head self-attention classifier.
    """

    def __init__(self, vocab_size, embed_dim, hidden_dim, label_size,
                 padding_idx, num_layers=1, num_heads=8, dropout_p=0.2):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        self.fc_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = embed_dim if i == 0 else hidden_dim
            self.fc_layers.append(nn.Linear(in_dim, hidden_dim))

        self.output = nn.Linear(hidden_dim, label_size)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, text):
        x = self.embedding(text)
        x, _ = self.attn(x, x, x)

        for fc in self.fc_layers:
            x = F.relu(fc(x))

        x = self.dropout(x)
        return self.output(x[:, -1, :])


# ===============================
# Model Factory
# ===============================

class ModelFactory:
    """
    Builds model by name.
    """

    @staticmethod
    def create(model_name, **kwargs):
        model_name = model_name.lower()

        if model_name == "rnn":
            return RNNClassifier(**kwargs)
        elif model_name == "lstm":
            return LSTMClassifier(**kwargs)
        elif model_name in ("attention", "selfattention"):
            return AttentionClassifier(**kwargs)

        raise ValueError(f"Unknown model name: {model_name}")


# ===============================
# Training Engine
# ===============================

class Trainer:
    """
    Full training / validation / testing engine with plotting.
    """

    def __init__(self, model, optimizer, criterion,
                 train_iter, val_iter, test_iter,
                 train_data, val_data, device=device,
                 model_name="model"):

        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion

        self.train_iter = train_iter
        self.val_iter = val_iter
        self.test_iter = test_iter

        self.train_data = train_data
        self.val_data = val_data

        self.device = device
        self.model_name = model_name

        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []

        os.makedirs("checkpoints", exist_ok=True)

    def run_epoch(self, iterator, train=True):
        if train:
            self.model.train()
        else:
            self.model.eval()

        epoch_loss = 0
        correct = 0

        with torch.set_grad_enabled(train):
            for batch in iterator:
                text, labels = batch.text.to(self.device), batch.label.to(self.device)

                logits = self.model(text)
                loss = self.criterion(logits, labels)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                epoch_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()

        return epoch_loss, correct

    def fit(self, epochs, lr, optimizer_name="opt"):
        best_accuracy = 0

        for epoch in range(epochs):
            tr_loss, tr_correct = self.run_epoch(self.train_iter, train=True)
            va_loss, va_correct = self.run_epoch(self.val_iter, train=False)

            tr_loss /= len(self.train_iter)
            va_loss /= len(self.val_iter)

            tr_acc = tr_correct / len(self.train_data)
            va_acc = va_correct / len(self.val_data)

            self.train_losses.append(tr_loss)
            self.val_losses.append(va_loss)
            self.train_accs.append(tr_acc)
            self.val_accs.append(va_acc)

            if va_acc > best_accuracy:
                best_accuracy = va_acc
                path = f"checkpoints/{self.model_name}_{optimizer_name}_{lr}_{epoch+1}.pth"
                torch.save(self.model.state_dict(), path)

            print(f"Epoch {epoch+1}/{epochs}  "
                  f"Train Loss: {tr_loss:.4f}  Train Acc: {tr_acc:.4f}  "
                  f"Val Loss: {va_loss:.4f}  Val Acc: {va_acc:.4f}")

    def test(self):
        self.model.eval()
        total_loss = 0
        total_correct = 0
        total_count = 0

        with torch.no_grad():
            for batch in self.test_iter:
                text, labels = batch.text.to(self.device), batch.label.to(self.device)
                logits = self.model(text)
                loss = self.criterion(logits, labels)
                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                total_correct += (preds == labels).sum().item()
                total_count += labels.size(0)

        avg_loss = total_loss / len(self.test_iter)
        accuracy = total_correct / total_count

        print(f"Test Loss: {avg_loss:.4f}, Test Accuracy: {accuracy:.4f}")

    def plot(self):
        plt.figure()
        plt.plot(self.train_losses, label="Train Loss")
        plt.plot(self.val_losses, label="Val Loss")
        plt.legend()
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.show()

        plt.figure()
        plt.plot(self.train_accs, label="Train Accuracy")
        plt.plot(self.val_accs, label="Val Accuracy")
        plt.legend()
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.show()


# ===============================
# Main
# ===============================

if __name__ == "__main__":
    batch_size = 32
    embed_dim = 128
    hidden_dim = 128
    epochs = 10
    lr = 0.001
    model_choice = "attention"   # rnn | lstm | attention

    dm = DatasetManager(batch_size=batch_size)
    prep = dm.prepare()

    model = ModelFactory.create(
        model_name=model_choice,
        vocab_size=prep["vocab_size"],
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        label_size=prep["label_size"],
        padding_idx=prep["padding_idx"]
    )

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    trainer = Trainer(
        model, optimizer, criterion,
        prep["train_iter"], prep["val_iter"], prep["test_iter"],
        prep["train_data"], prep["val_data"],
        device=device, model_name=model_choice
    )

    trainer.fit(epochs, lr, optimizer_name="Adam")
    trainer.plot()
    trainer.test()
