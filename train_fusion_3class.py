import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from collections import Counter

MS = r"E:\OralSenseAI_MedSigLIP\models"
DN = r"E:\OralSenseAI\models"

CLASS_NAMES = ["Well", "Moderate", "Poor"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_tensor(path):
    try:
        return torch.load(path, map_location=DEVICE, weights_only=True)
    except Exception:
        return torch.load(path, map_location=DEVICE)


class FusionHead(nn.Module):
    def __init__(self, dd=1024, md=1152, p=512, nc=3):
        super().__init__()

        self.pd = nn.Linear(dd, p)
        self.pm = nn.Linear(md, p)

        layer = nn.TransformerEncoderLayer(p, 4, 1024, 0.1, batch_first=True)
        self.tr = nn.TransformerEncoder(layer, 2)

        self.at = nn.Linear(p, 1)

        self.clf = nn.Sequential(
            nn.Linear(p * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, nc)
        )

    def forward(self, d, m):
        td = self.pd(d)
        tm = self.pm(m)

        t = torch.stack([td, tm], dim=1)
        o = self.tr(t)

        w = torch.softmax(self.at(o), dim=1)
        pooled = (w * o).sum(dim=1)

        fused = torch.cat([pooled, td, tm], dim=1)
        return self.clf(fused), w.squeeze(-1)


def main():
    print("=" * 70)
    print("Fusion — 3 CLASS ONLY")
    print("=" * 70)

    de_path = os.path.join(DN, "densenet_3class_embeddings.pth")
    dl_path = os.path.join(DN, "densenet_3class_labels.pth")

    me_path = os.path.join(MS, "lora_medsiglip_3class_embeddings.pth")
    ml_path = os.path.join(MS, "lora_medsiglip_3class_labels.pth")

    for p in [de_path, dl_path, me_path, ml_path]:
        if not os.path.exists(p):
            print("ERROR: Missing file:", p)
            return

    de = load_tensor(de_path).float()
    dl = load_tensor(dl_path).long()

    me = load_tensor(me_path).float()
    ml = load_tensor(ml_path).long()

    if not torch.equal(dl, ml):
        print("ERROR: DenseNet labels and LoRA labels do not match.")
        return

    labels = dl
    labels_np = labels.cpu().numpy()

    idx = list(range(len(labels_np)))

    tr_i, temp_i = train_test_split(
        idx, test_size=0.3, random_state=42, stratify=labels_np
    )

    val_i, test_i = train_test_split(
        temp_i, test_size=0.5, random_state=42,
        stratify=[labels_np[i] for i in temp_i]
    )

    print(f"Train: {len(tr_i)} | Val: {len(val_i)} | Test: {len(test_i)}")

    Xd_tr = de[tr_i].to(DEVICE)
    Xm_tr = me[tr_i].to(DEVICE)
    y_tr = labels[tr_i].to(DEVICE)

    Xd_va = de[val_i].to(DEVICE)
    Xm_va = me[val_i].to(DEVICE)
    y_va = labels[val_i].to(DEVICE)

    Xd_te = de[test_i].to(DEVICE)
    Xm_te = me[test_i].to(DEVICE)
    y_te = labels[test_i].to(DEVICE)

    counts = Counter(labels_np)
    tot = sum(counts.values())

    cw = torch.tensor(
        [tot / (3 * counts.get(i, 1)) for i in range(3)],
        dtype=torch.float32
    ).to(DEVICE)

    crit = nn.CrossEntropyLoss(weight=cw)

    model = FusionHead(de.shape[1], me.shape[1], nc=3).to(DEVICE)

    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)

    ds = torch.utils.data.TensorDataset(Xd_tr, Xm_tr, y_tr)
    loader = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)

    best = -1.0
    model_path = os.path.join(MS, "fusion_3class.pth")

    for ep in range(50):
        model.train()

        c = t = 0
        loss_sum = 0.0

        for bd, bm, by in loader:
            opt.zero_grad()

            logits, _ = model(bd, bm)
            loss = crit(logits, by)

            loss.backward()
            opt.step()

            c += (logits.argmax(1) == by).sum().item()
            t += by.size(0)
            loss_sum += loss.item() * by.size(0)

        train_acc = 100 * c / t

        model.eval()

        with torch.no_grad():
            val_out, _ = model(Xd_va, Xm_va)
            val_loss = crit(val_out, y_va).item()
            val_acc = 100 * (val_out.argmax(1) == y_va).sum().item() / y_va.size(0)

        sch.step(val_loss)

        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), model_path)

        if (ep + 1) % 10 == 0:
            print(f"Epoch {ep+1} | Train {train_acc:.2f}% | Val {val_acc:.2f}%")

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    with torch.no_grad():
        train_out, _ = model(Xd_tr, Xm_tr)
        train_acc = 100 * (train_out.argmax(1) == y_tr).sum().item() / y_tr.size(0)

        val_out, _ = model(Xd_va, Xm_va)
        val_acc = 100 * (val_out.argmax(1) == y_va).sum().item() / y_va.size(0)

        test_out, attn_w = model(Xd_te, Xm_te)

        probs = torch.softmax(test_out, dim=1).cpu().numpy()
        mean_w = attn_w.mean(0)

    y_true = y_te.cpu().numpy()
    y_pred = probs.argmax(1)

    test_acc = accuracy_score(y_true, y_pred) * 100

    try:
        aucm = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
    except Exception:
        aucm = 0.0

    print(f"Fusion 3-class | Train {train_acc:.2f} | Val {val_acc:.2f} | Test {test_acc:.2f} | AUC {aucm:.4f}")
    print(f"Attention weights -> DenseNet: {mean_w[0]*100:.2f}% | MedSigLIP: {mean_w[1]*100:.2f}%")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    json.dump(
        {"test_acc": test_acc, "auc": aucm},
        open(os.path.join(MS, "metrics_fusion_3class.json"), "w"),
        indent=2
    )

    results = {}

    files = {
        "DenseNet121": os.path.join(DN, "metrics_densenet_3class.json"),
        "MedSigLIP Frozen": os.path.join(MS, "metrics_frozen_3class.json"),
        "MedSigLIP LoRA": os.path.join(MS, "metrics_lora_3class.json"),
        "Fusion": os.path.join(MS, "metrics_fusion_3class.json")
    }

    for name, path in files.items():
        if os.path.exists(path):
            m = json.load(open(path))
            results[name] = {"test_acc": m.get("test_acc", 0.0), "auc": m.get("auc", 0.0)}

    json.dump(results, open(os.path.join(MS, "comparison_3class.json"), "w"), indent=2)

    print("✅ Fusion 3-class + comparison saved")


if __name__ == "__main__":
    main()