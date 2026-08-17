import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from transformers import AutoProcessor, AutoModel
from peft import get_peft_model, LoraConfig, PeftModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from collections import Counter
from tqdm import tqdm

MODEL_ID = "google/medsiglip-448"
DATA_DIR = r"E:\OralSenseAI\raw_augmented"
SAVE_DIR = r"E:\OralSenseAI_MedSigLIP\models"

CLASS_NAMES = ["Well", "Moderate", "Poor"]
CLASS_MAP = {n: i for i, n in enumerate(CLASS_NAMES)}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

BATCH = 4
EPOCHS = 3

os.makedirs(SAVE_DIR, exist_ok=True)

train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.1, 0.1, 0.1, 0.1)
])


class SDS(Dataset):
    def __init__(self, items, proc, aug=False):
        self.items = items
        self.proc = proc
        self.aug = aug

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, l = self.items[i]
        img = Image.open(p).convert("RGB")

        if self.aug:
            img = train_tf(img)

        pv = self.proc(images=img, return_tensors="pt")["pixel_values"][0]
        return pv, l


def get_feat(out):
    if getattr(out, "pooler_output", None) is not None:
        return out.pooler_output

    if getattr(out, "image_embeds", None) is not None:
        return out.image_embeds

    if getattr(out, "last_hidden_state", None) is not None:
        return out.last_hidden_state.mean(dim=1)

    raise RuntimeError("Cannot extract vision features")


def main():
    print("=" * 70)
    print("MedSigLIP + LoRA — 3 CLASS ONLY")
    print("=" * 70)

    proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

    model = AutoModel.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        trust_remote_code=True
    )

    model.vision_model = get_peft_model(
        model.vision_model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none"
        )
    )

    model.vision_model.print_trainable_parameters()

    try:
        model.vision_model.gradient_checkpointing_enable()
        model.vision_model.enable_input_require_grads()
    except Exception:
        pass

    model = model.to(DEVICE)

    vc = getattr(model.config, "vision_config", None)
    hidden_size = getattr(vc, "hidden_size", 1152) if vc is not None else 1152

    head = nn.Linear(hidden_size, 3).to(DEVICE, DTYPE)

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

    tr = DataLoader(SDS([items[i] for i in tr_i], proc, True), batch_size=BATCH, shuffle=True, num_workers=0)
    va = DataLoader(SDS([items[i] for i in val_i], proc), batch_size=BATCH, shuffle=False, num_workers=0)
    te = DataLoader(SDS([items[i] for i in test_i], proc), batch_size=BATCH, shuffle=False, num_workers=0)

    counts = Counter(labels)
    tot = sum(counts.values())

    cw = torch.tensor(
        [tot / (3 * counts.get(i, 1)) for i in range(3)],
        dtype=torch.float32
    ).to(DEVICE)

    crit = nn.CrossEntropyLoss(weight=cw)

    params = list(head.parameters()) + [p for p in model.vision_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4, eps=1e-4)

    best = -1.0
    adapter_dir = os.path.join(SAVE_DIR, "lora_adapter_3class")
    head_path = os.path.join(SAVE_DIR, "lora_head_3class.pth")

    for epoch in range(EPOCHS):
        model.train()
        head.train()

        c = t = 0
        ls = 0.0

        for pv, y in tqdm(tr, desc=f"Ep{epoch+1}"):
            pv = pv.to(DEVICE, DTYPE)
            y = y.to(DEVICE)

            opt.zero_grad()

            out = model.vision_model(pixel_values=pv)
            feat = get_feat(out)

            logits = head(feat).float()
            loss = crit(logits, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            c += (logits.argmax(1) == y).sum().item()
            t += y.size(0)
            ls += loss.item() * y.size(0)

        train_acc = 100 * c / t

        model.eval()
        head.eval()

        vc_correct = vn = 0

        with torch.no_grad():
            for pv, y in va:
                pv = pv.to(DEVICE, DTYPE)
                y = y.to(DEVICE)

                out = model.vision_model(pixel_values=pv)
                feat = get_feat(out)
                logits = head(feat).float()

                vc_correct += (logits.argmax(1) == y).sum().item()
                vn += y.size(0)

        val_acc = 100 * vc_correct / vn

        print(f"Epoch {epoch+1}/{EPOCHS} | Train {train_acc:.2f}% | Val {val_acc:.2f}%")

        if val_acc > best:
            best = val_acc
            model.vision_model.save_pretrained(adapter_dir)
            torch.save(head.state_dict(), head_path)

    # Reload best model
    em = AutoModel.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        trust_remote_code=True
    )

    em.vision_model = PeftModel.from_pretrained(em.vision_model, adapter_dir)
    em = em.to(DEVICE).eval()

    eh = nn.Linear(hidden_size, 3).to(DEVICE, DTYPE)
    eh.load_state_dict(torch.load(head_path, map_location=DEVICE))
    eh.eval()

    def acc_of(loader):
        c = t = 0
        P, Y = [], []

        with torch.no_grad():
            for pv, y in loader:
                pv = pv.to(DEVICE, DTYPE)
                y = y.to(DEVICE)

                out = em.vision_model(pixel_values=pv)
                feat = get_feat(out)

                logits = eh(feat).float()

                c += (logits.argmax(1) == y).sum().item()
                t += y.size(0)

                P.append(torch.softmax(logits, dim=1).cpu())
                Y.append(y.cpu())

        acc = 100 * c / t
        return acc, torch.cat(P).numpy(), torch.cat(Y).numpy()

    train_acc, _, _ = acc_of(tr)
    val_acc, _, _ = acc_of(va)
    test_acc, P, Y = acc_of(te)

    try:
        aucm = roc_auc_score(Y, P, multi_class="ovr", average="macro")
    except Exception:
        aucm = 0.0

    print(f"LoRA 3-class | Train {train_acc:.2f} | Val {val_acc:.2f} | Test {test_acc:.2f} | AUC {aucm:.4f}")

    json.dump(
        {
            "train_acc": train_acc,
            "val_acc": val_acc,
            "test_acc": test_acc,
            "auc": aucm
        },
        open(os.path.join(SAVE_DIR, "metrics_lora_3class.json"), "w"),
        indent=2
    )

    # Save embeddings for app / fusion
    all_feats = []
    full_loader = DataLoader(SDS(items, proc), batch_size=BATCH, shuffle=False, num_workers=0)

    with torch.no_grad():
        for pv, _ in tqdm(full_loader, desc="Embeddings"):
            pv = pv.to(DEVICE, DTYPE)
            out = em.vision_model(pixel_values=pv)
            feat = get_feat(out)
            all_feats.append(feat.cpu().float())

    torch.save(torch.cat(all_feats), os.path.join(SAVE_DIR, "lora_medsiglip_3class_embeddings.pth"))
    torch.save(torch.tensor(labels, dtype=torch.long), os.path.join(SAVE_DIR, "lora_medsiglip_3class_labels.pth"))

    print("✅ LoRA 3-class done + embeddings saved")


if __name__ == "__main__":
    main()