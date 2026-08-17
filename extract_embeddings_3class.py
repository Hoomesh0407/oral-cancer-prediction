import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from transformers import AutoProcessor, AutoModel
from tqdm import tqdm

MODEL_ID = "google/medsiglip-448"
DATA_DIR = r"E:\OralSenseAI\raw_augmented"
SAVE_DIR = r"E:\OralSenseAI_MedSigLIP\models"

CLASS_NAMES = ["Well", "Moderate", "Poor"]
CLASS_MAP = {n: i for i, n in enumerate(CLASS_NAMES)}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

BATCH = 4

os.makedirs(SAVE_DIR, exist_ok=True)


class SDS(Dataset):
    def __init__(self, items, proc):
        self.items = items
        self.proc = proc

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, l = self.items[i]
        img = Image.open(p).convert("RGB")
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
    print("Extract Frozen MedSigLIP Embeddings — 3 CLASS ONLY")
    print("=" * 70)

    proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

    model = AutoModel.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        trust_remote_code=True
    ).to(DEVICE).eval()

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

    loader = DataLoader(SDS(items, proc), batch_size=BATCH, shuffle=False, num_workers=0)

    all_feats = []
    all_labels = []

    with torch.no_grad():
        for pv, y in tqdm(loader, desc="Embeddings"):
            pv = pv.to(DEVICE, DTYPE)

            # IMPORTANT: use vision tower only, not full model
            out = model.vision_model(pixel_values=pv)
            feat = get_feat(out)

            feat = F.normalize(feat.float(), dim=1)

            all_feats.append(feat.cpu())
            all_labels.append(y)

    torch.save(torch.cat(all_feats), os.path.join(SAVE_DIR, "medsiglip_embeddings_3class.pth"))
    torch.save(torch.cat(all_labels), os.path.join(SAVE_DIR, "medsiglip_labels_3class.pth"))

    print("✅ Frozen 3-class embeddings saved")


if __name__ == "__main__":
    main()