import os, json
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from transformers import AutoProcessor, AutoModel
from peft import get_peft_model, LoraConfig
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score, roc_curve, auc)
from collections import Counter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

MODEL_ID = "google/medsiglip-448"
SOURCE_AUG_PATH = r"E:\OralSenseAI\raw_augmented"
SAVE_DIR = r"E:\OralSenseAI_MedSigLIP\models"
CLASS_NAMES = ['Dysplasia', 'Well', 'Moderate', 'Poor']
CLASS_MAP = {n: i for i, n in enumerate(CLASS_NAMES)}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4     # if CUDA OOM, set to 2 or 1
EPOCHS = 3

train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15), transforms.ColorJitter(0.1, 0.1, 0.1, 0.1)])

class SlideDataset(Dataset):
    def __init__(self, items, processor, augment=False):
        self.items = items; self.processor = processor; self.augment = augment
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert('RGB')
        if self.augment: img = train_tf(img)
        pv = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
        return pv, label

def main():
    print("=" * 70)
    print("MedSigLIP-448 + LoRA/PEFT (PURE FP16 - no dtype conflicts)")
    print("Device:", DEVICE)
    print("=" * 70)

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16, trust_remote_code=True)

    lora_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                          lora_dropout=0.05, bias="none")
    model.vision_model = get_peft_model(model.vision_model, lora_cfg)
    model.vision_model.print_trainable_parameters()
    try:
        model.vision_model.gradient_checkpointing_enable()
        model.vision_model.enable_input_require_grads()
    except Exception: pass
    model = model.to(DEVICE)

    hidden = model.config.vision_config.hidden_size
    head = nn.Linear(hidden, 4).to(DEVICE, torch.float16)   # FP16 head

    items = []
    for cls in CLASS_NAMES:
        folder = os.path.join(SOURCE_AUG_PATH, cls)
        for f in os.listdir(folder):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                items.append((os.path.join(folder, f), CLASS_MAP[cls]))
    labels = [l for _, l in items]
    tr_i, temp_i = train_test_split(range(len(items)), test_size=0.3, random_state=42, stratify=labels)
    val_i, test_i = train_test_split(temp_i, test_size=0.5, random_state=42,
                                     stratify=[labels[i] for i in temp_i])
    tr_items = [items[i] for i in tr_i]; val_items = [items[i] for i in val_i]; test_items = [items[i] for i in test_i]

    tr_loader = DataLoader(SlideDataset(tr_items, processor, True), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    va_loader = DataLoader(SlideDataset(val_items, processor, False), batch_size=BATCH_SIZE, num_workers=0)
    te_loader = DataLoader(SlideDataset(test_items, processor, False), batch_size=BATCH_SIZE, num_workers=0)

    counts = Counter(labels); tot = sum(counts.values())
    cw = torch.tensor([tot / (4 * counts[i]) for i in range(4)], dtype=torch.float16).to(DEVICE)  # FP16 weights
    criterion = nn.CrossEntropyLoss(weight=cw)

    params = list(head.parameters()) + [p for p in model.vision_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=1e-4, eps=1e-4)  # FP16-safe eps

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val = 0.0

    for epoch in range(EPOCHS):
        model.train(); head.train()
        correct = total_n = 0; running = 0.0
        for pv, y in tqdm(tr_loader, desc=f"Epoch {epoch+1} train"):
            pv = pv.to(DEVICE, torch.float16); y = y.to(DEVICE)
            optimizer.zero_grad()
            logits = head(model.vision_model(pixel_values=pv).pooler_output)   # all FP16
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)   # FP16 stability
            optimizer.step()
            correct += (logits.argmax(1) == y).sum().item(); total_n += y.size(0)
            running += loss.item() * y.size(0)
        train_loss, train_acc = running / total_n, 100 * correct / total_n

        model.eval(); head.eval()
        vc = vn = 0; vloss = 0.0
        with torch.no_grad():
            for pv, y in va_loader:
                pv = pv.to(DEVICE, torch.float16); y = y.to(DEVICE)
                logits = head(model.vision_model(pixel_values=pv).pooler_output)
                vloss += criterion(logits, y).item() * y.size(0)
                vc += (logits.argmax(1) == y).sum().item(); vn += y.size(0)
        val_loss, val_acc = vloss / vn, 100 * vc / vn
        history['train_loss'].append(train_loss); history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss); history['val_acc'].append(val_acc)
        print(f"Epoch {epoch+1}/{EPOCHS} | Train {train_acc:.2f}% | Val {val_acc:.2f}%")
        if val_acc > best_val:
            best_val = val_acc
            model.vision_model.save_pretrained(os.path.join(SAVE_DIR, "lora_adapter"))
            torch.save(head.state_dict(), os.path.join(SAVE_DIR, "lora_head.pth"))

    print(f"\nBest Val Accuracy: {best_val:.2f}%")

    # ================= TEST EVAL + ROC-AUC + CM =================
    model.eval(); head.eval()
    all_probs, all_true = [], []
    with torch.no_grad():
        for pv, y in te_loader:
            pv = pv.to(DEVICE, torch.float16)
            logits = head(model.vision_model(pixel_values=pv).pooler_output)
            all_probs.append(torch.softmax(logits.float(), dim=-1).cpu())
            all_true.append(y)
    probs = torch.cat(all_probs).numpy(); y_true = torch.cat(all_true).numpy()
    y_pred = probs.argmax(1)
    test_acc = accuracy_score(y_true, y_pred) * 100
    auc_macro = roc_auc_score(y_true, probs, multi_class='ovr', average='macro')

    print(f"\nTest Accuracy: {test_acc:.2f}% | Macro ROC-AUC: {auc_macro:.4f}")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    json.dump({"val_acc": best_val, "test_acc": test_acc, "auc": auc_macro},
              open(os.path.join(SAVE_DIR, "metrics_lora.json"), "w"), indent=2)

    er = range(1, EPOCHS + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(er, history['train_acc'], label='Train'); plt.plot(er, history['val_acc'], label='Val')
    plt.title('MedSigLIP + LoRA: Accuracy'); plt.xlabel('Epoch'); plt.ylabel('%')
    plt.legend(); plt.grid(alpha=0.4); plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "lora_accuracy_graph.png"), dpi=150); plt.close()
    plt.figure(figsize=(10, 5))
    plt.plot(er, history['train_loss'], label='Train'); plt.plot(er, history['val_loss'], label='Val')
    plt.title('MedSigLIP + LoRA: Loss'); plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.legend(); plt.grid(alpha=0.4); plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "lora_loss_graph.png"), dpi=150); plt.close()

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f'MedSigLIP + LoRA - Confusion Matrix ({test_acc:.2f}%)')
    plt.tight_layout(); plt.savefig(os.path.join(SAVE_DIR, "lora_confusion_matrix.png"), dpi=150); plt.close()

    plt.figure(figsize=(8, 6))
    for i, cls in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve((y_true == i).astype(int), probs[:, i])
        plt.plot(fpr, tpr, label=f'{cls} (AUC={auc(fpr, tpr):.3f})')
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    plt.title(f'MedSigLIP + LoRA - ROC Curves (macro AUC={auc_macro:.3f})')
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right'); plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "lora_roc_auc.png"), dpi=150); plt.close()
    print(f"\n✅ All LoRA results saved to {SAVE_DIR}")

if __name__ == "__main__":
    main()