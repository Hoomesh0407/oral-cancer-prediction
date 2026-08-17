import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from collections import Counter

SAVE_DIR = r"E:\OralSenseAI_MedSigLIP\models"
CLASS_NAMES = ["Well", "Moderate", "Poor"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tensor(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu")


class MedSigLIPClassifier(nn.Module):
    def __init__(self, input_dim, num_classes=3):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(x)


def main():
    print("=" * 70)
    print("Frozen MedSigLIP Classifier — 3 CLASS ONLY")
    print("=" * 70)

    emb_path = os.path.join(SAVE_DIR, "medsiglip_embeddings_3class.pth")
    lab_path = os.path.join(SAVE_DIR, "medsiglip_labels_3class.pth")

    if not os.path.exists(emb_path) or not os.path.exists(lab_path):
        print("ERROR: Run extract_embeddings_3class.py first.")
        return

    embeddings = load_tensor(emb_path).float()
    labels = load_tensor(lab_path).long()

    print(f"Loaded {len(embeddings)} embeddings | dim = {embeddings.shape[1]}")

    labels_np = labels.numpy()

    X_train, X_temp, y_train, y_temp = train_test_split(
        embeddings, labels, test_size=0.3, random_state=42, stratify=labels_np
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp.numpy()
    )

    X_train = X_train.to(DEVICE)
    X_val = X_val.to(DEVICE)
    X_test = X_test.to(DEVICE)

    y_train = y_train.to(DEVICE)
    y_val = y_val.to(DEVICE)
    y_test = y_test.to(DEVICE)

    counts = Counter(y_train.cpu().numpy())
    total = sum(counts.values())

    weights = torch.tensor(
        [total / (3 * counts.get(i, 1)) for i in range(3)],
        dtype=torch.float32
    ).to(DEVICE)

    model = MedSigLIPClassifier(embeddings.shape[1], num_classes=3).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    epochs = 30
    batch_size = 128
    best_val_acc = -1.0

    train_ds = torch.utils.data.TensorDataset(X_train, y_train)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model_path = os.path.join(SAVE_DIR, "medsiglip_classifier_3class.pth")

    for epoch in range(epochs):
        model.train()

        running_loss = 0.0
        correct = total_n = 0

        for bx, by in train_loader:
            optimizer.zero_grad()

            out = model(bx)
            loss = criterion(out, by)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * bx.size(0)
            correct += (out.argmax(1) == by).sum().item()
            total_n += by.size(0)

        train_loss = running_loss / total_n
        train_acc = 100 * correct / total_n

        model.eval()

        with torch.no_grad():
            val_out = model(X_val)
            val_loss = criterion(val_out, y_val).item()
            val_acc = 100 * (val_out.argmax(1) == y_val).sum().item() / y_val.size(0)

        scheduler.step(val_loss)

        if (epoch + 1) % 5 == 0 or val_acc > best_val_acc:
            print(f"Epoch {epoch+1:02d}/{epochs} | Train {train_acc:.2f}% | Val {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_path)

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    with torch.no_grad():
        test_out = model(X_test)
        test_probs = torch.softmax(test_out, dim=1).cpu().numpy()
        test_pred = test_out.argmax(1).cpu().numpy()

    y_true = y_test.cpu().numpy()

    test_acc = accuracy_score(y_true, test_pred) * 100

    try:
        aucm = roc_auc_score(y_true, test_probs, multi_class="ovr", average="macro")
    except Exception:
        aucm = 0.0

    print(f"\nFrozen 3-class | Test Accuracy: {test_acc:.2f}% | AUC: {aucm:.4f}")
    print(classification_report(y_true, test_pred, target_names=CLASS_NAMES, digits=4))

    json.dump(
        {"test_acc": test_acc, "auc": aucm},
        open(os.path.join(SAVE_DIR, "metrics_frozen_3class.json"), "w"),
        indent=2
    )

    print("✅ Frozen 3-class classifier done")


if __name__ == "__main__":
    main()