import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from collections import Counter
from tqdm import tqdm

DATA_DIR = r"E:\OralSenseAI\raw_augmented"
SAVE_DIR = r"E:\OralSenseAI\models"

CLASS_NAMES = ["Well", "Moderate", "Poor"]
CLASS_MAP = {n: i for i, n in enumerate(CLASS_NAMES)}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 16
EPOCHS = 6

os.makedirs(SAVE_DIR, exist_ok=True)

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.1, 0.1, 0.1, 0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


class DS(Dataset):
    def __init__(self, items, tf):
        self.items = items
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, l = self.items[i]
        img = Image.open(p).convert("RGB")
        return self.tf(img), l


def make_model():
    try:
        m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    except Exception:
        m = models.densenet121(pretrained=True)

    nf = m.classifier.in_features
    m.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(nf, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, 3)
    )
    return m


def evaluate(model, loader):
    model.eval()
    P, Y = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            out = model(x)
            P.append(torch.softmax(out, dim=1).cpu())
            Y.append(y)

    P = torch.cat(P).numpy()
    Y = torch.cat(Y).numpy()

    acc = accuracy_score(Y, P.argmax(1)) * 100

    try:
        auc = roc_auc_score(Y, P, multi_class="ovr", average="macro")
    except Exception:
        auc = 0.0

    return acc, auc


def main():
    print("=" * 70)
    print("DenseNet121 — 3 CLASS ONLY")
    print("=" * 70)

    items = []
    for c in CLASS_NAMES:
        fo = os.path.join(DATA_DIR, c)
        if not os.path.isdir(fo):
            continue

        for f in sorted(os.listdir(fo)):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                items.append((os.path.join(fo, f), CLASS_MAP[c]))

    if len(items) == 0:
        print("ERROR: No images found in:", DATA_DIR)
        return

    labels = [l for _, l in items]

    tr_i, temp_i = train_test_split(
        range(len(items)), test_size=0.3, random_state=42, stratify=labels
    )

    val_i, test_i = train_test_split(
        temp_i, test_size=0.5, random_state=42,
        stratify=[labels[i] for i in temp_i]
    )

    print(f"Train: {len(tr_i)} | Val: {len(val_i)} | Test: {len(test_i)}")

    tr = DataLoader(DS([items[i] for i in tr_i], train_tf), batch_size=BATCH, shuffle=True, num_workers=0)
    va = DataLoader(DS([items[i] for i in val_i], eval_tf), batch_size=BATCH, shuffle=False, num_workers=0)
    te = DataLoader(DS([items[i] for i in test_i], eval_tf), batch_size=BATCH, shuffle=False, num_workers=0)

    train_labels = [labels[i] for i in tr_i]
    counts = Counter(train_labels)
    tot = len(train_labels)

    cw = torch.tensor(
        [tot / (3 * counts.get(i, 1)) for i in range(3)],
        dtype=torch.float32
    ).to(DEVICE)

    crit = nn.CrossEntropyLoss(weight=cw)
    model = make_model().to(DEVICE)

    opt = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best = -1.0
    best_path = os.path.join(SAVE_DIR, "densenet_3class.pth")

    for ep in range(EPOCHS):
        model.train()
        c = t = 0
        ls = 0.0

        for x, y in tqdm(tr, desc=f"Ep{ep+1}"):
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()

            c += (out.argmax(1) == y).sum().item()
            t += y.size(0)
            ls += loss.item() * y.size(0)

        train_acc = 100 * c / t
        val_acc, _ = evaluate(model, va)

        print(f"Epoch {ep+1}/{EPOCHS} | Train {train_acc:.2f}% | Val {val_acc:.2f}%")

        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=DEVICE))

    test_acc, test_auc = evaluate(model, te)

    print(f"DenseNet 3-class | Test Acc: {test_acc:.2f}% | AUC: {test_auc:.4f}")

    json.dump(
        {"test_acc": test_acc, "auc": test_auc},
        open(os.path.join(SAVE_DIR, "metrics_densenet_3class.json"), "w"),
        indent=2
    )

    # Save embeddings for fusion
    model.classifier = nn.Identity()
    model.eval()

    all_feats = []
    all_labels = []

    full_loader = DataLoader(DS(items, eval_tf), batch_size=BATCH, shuffle=False, num_workers=0)

    with torch.no_grad():
        for x, y in tqdm(full_loader, desc="Embeddings"):
            x = x.to(DEVICE)
            feats = model(x)
            all_feats.append(feats.cpu())
            all_labels.append(y)

    torch.save(torch.cat(all_feats), os.path.join(SAVE_DIR, "densenet_3class_embeddings.pth"))
    torch.save(torch.cat(all_labels), os.path.join(SAVE_DIR, "densenet_3class_labels.pth"))

    print("✅ DenseNet 3-class training + embeddings done")


if __name__ == "__main__":
    main()