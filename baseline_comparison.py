import os, json
import torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

RAW_AUG = r"E:\OralSenseAI\raw_augmented"
DENSENET_W = r"E:\OralSenseAI\models\densenet_final.pth"
MS_DIR = r"E:\OralSenseAI_MedSigLIP\models"
FU_DIR = r"E:\OralSenseAI_Fusion\models"
CLASS_NAMES = ['Dysplasia', 'Well', 'Moderate', 'Poor']
CLASS_MAP = {n: i for i, n in enumerate(CLASS_NAMES)}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tf224 = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

class DS(Dataset):
    def __init__(self, items, tf): self.items, self.tf = items, tf
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, l = self.items[i]
        return self.tf(Image.open(p).convert('RGB')), l

def build_densenet():
    m = models.densenet121(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(0.4), nn.Linear(m.classifier.in_features, 256), nn.ReLU(),
        nn.Dropout(0.3), nn.Linear(256, 4))
    return m

class MLPHead(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.classifier = nn.Sequential(nn.Linear(d,512),nn.ReLU(),nn.Dropout(.3),nn.Linear(512,256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,4))
    def forward(s, x): return s.classifier(x)

# MUST match train_fusion.py EXACTLY (proj_d/proj_m/transformer/attn/classifier)
class FusionHead(nn.Module):
    def __init__(self, d_dim=1024, m_dim=1152, proj=512, num_classes=4):
        super().__init__()
        self.proj_d = nn.Linear(d_dim, proj)
        self.proj_m = nn.Linear(m_dim, proj)
        layer = nn.TransformerEncoderLayer(d_model=proj, nhead=4, dim_feedforward=1024,
                                           dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.attn = nn.Linear(proj, 1)
        self.classifier = nn.Sequential(
            nn.Linear(proj * 3, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes))

    def forward(self, d_feat, m_feat):
        td = self.proj_d(d_feat)
        tm = self.proj_m(m_feat)
        tokens = torch.stack([td, tm], dim=1)
        out = self.transformer(tokens)
        w = torch.softmax(self.attn(out), dim=1)
        pooled = (w * out).sum(dim=1)
        fused = torch.cat([pooled, td, tm], dim=1)
        return self.classifier(fused)

def probs_of(loader, fn):
    P, Y = [], []
    with torch.no_grad():
        for x, y in loader:
            P.append(torch.softmax(fn(x.to(DEVICE)).float(), -1).cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()

def main():
    items = []
    for c in CLASS_NAMES:
        fo = os.path.join(RAW_AUG, c)
        for f in os.listdir(fo):
            if f.lower().endswith(('.png','.jpg','.jpeg')): items.append((os.path.join(fo,f), CLASS_MAP[c]))
    labels = [l for _, l in items]
    tr, temp = train_test_split(range(len(items)), test_size=.3, random_state=42, stratify=labels)
    va, te = train_test_split(temp, test_size=.5, random_state=42, stratify=[labels[i] for i in temp])
    te_items = [items[i] for i in te]
    loader224 = DataLoader(DS(te_items, tf224), batch_size=32, num_workers=0)

    results = {}

    # 1) DenseNet121 baseline (custom head)
    dn = build_densenet(); dn.load_state_dict(torch.load(DENSENET_W, map_location=DEVICE))
    dn = dn.to(DEVICE).eval()
    P, Y = probs_of(loader224, lambda x: dn(x))
    results['DenseNet121 (baseline)'] = (accuracy_score(Y, P.argmax(1))*100, roc_auc_score(Y, P, multi_class='ovr'))

    # 2) MedSigLIP frozen + MLP head
    emb = torch.load(os.path.join(MS_DIR, "medsiglip_embeddings.pth"), weights_only=True)
    lab = torch.load(os.path.join(MS_DIR, "medsiglip_labels.pth"), weights_only=True)
    h = MLPHead(emb.shape[1]); h.load_state_dict(torch.load(os.path.join(MS_DIR, "medsiglip_classifier.pth"), weights_only=True))
    h = h.to(DEVICE).eval()
    Xt, yt = emb[te].to(DEVICE), lab[te]
    with torch.no_grad(): P = torch.softmax(h(Xt).float(), -1).cpu().numpy(); Y = yt.numpy()
    results['MedSigLIP + MLP (frozen)'] = (accuracy_score(Y, P.argmax(1))*100, roc_auc_score(Y, P, multi_class='ovr'))

    # 3) MedSigLIP + LoRA
    mj = os.path.join(MS_DIR, "metrics_lora.json")
    if os.path.exists(mj):
        m = json.load(open(mj)); results['MedSigLIP + LoRA (ours)'] = (m['test_acc'], m['auc'])

    # 4) Fusion
    if os.path.exists(os.path.join(FU_DIR, "fusion_best.pth")):
        de = torch.load(os.path.join(FU_DIR, "densenet_embeddings.pth"), weights_only=True)
        me = torch.load(os.path.join(MS_DIR, "medsiglip_embeddings.pth"), weights_only=True)
        fh = FusionHead(); fh.load_state_dict(torch.load(os.path.join(FU_DIR, "fusion_best.pth"), weights_only=True))
        fh = fh.to(DEVICE).eval()
        with torch.no_grad():
            P = torch.softmax(fh(de[te].to(DEVICE), me[te].to(DEVICE)).float(), -1).cpu().numpy(); Y = lab[te].numpy()
        results['Fusion (CNN+ViT attn)'] = (accuracy_score(Y, P.argmax(1))*100, roc_auc_score(Y, P, multi_class='ovr'))

    print("=" * 70)
    print(f"{'Model':<28}{'Test Acc %':>11}{'Macro AUC':>11}")
    print("-" * 70)
    for k, (a, u) in results.items():
        print(f"{k:<28}{a:>10.2f}{u:>11.4f}")
    print("=" * 70)

    names = list(results.keys()); accs = [results[k][0] for k in names]; aucs = [results[k][1] for k in names]
    x = range(len(names))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].bar(x, accs, color=['#38bdf8','#a78bfa','#34d399','#f5b04a'][:len(names)])
    ax[0].set_xticks(list(x)); ax[0].set_xticklabels(names, rotation=15)
    ax[0].set_ylabel('Test Accuracy (%)'); ax[0].set_title('Test Accuracy'); ax[0].grid(alpha=.3, axis='y')
    ax[1].bar(x, aucs, color=['#38bdf8','#a78bfa','#34d399','#f5b04a'][:len(names)])
    ax[1].set_xticks(list(x)); ax[1].set_xticklabels(names, rotation=15)
    ax[1].set_ylabel('Macro AUC'); ax[1].set_ylim(0.9, 1.0); ax[1].set_title('ROC-AUC'); ax[1].grid(alpha=.3, axis='y')
    plt.tight_layout(); plt.savefig(os.path.join(MS_DIR, "baseline_comparison.png"), dpi=150); plt.close()
    json.dump({k: {"test_acc": v[0], "auc": v[1]} for k, v in results.items()},
              open(os.path.join(MS_DIR, "baseline_comparison.json"), "w"), indent=2)
    print(f"\n✅ Comparison saved to {MS_DIR}\\baseline_comparison.png")

if __name__ == "__main__":
    main()