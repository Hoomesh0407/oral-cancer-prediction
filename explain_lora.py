import os
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoProcessor, AutoModel
from peft import PeftModel
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

MODEL_ID = "google/medsiglip-448"
RAW_PATH = r"E:\OralSenseAI\raw"
SAVE_DIR = r"E:\OralSenseAI_MedSigLIP\models"
OUT_DIR = r"E:\OralSenseAI_MedSigLIP\explainability"
os.makedirs(OUT_DIR, exist_ok=True)
CLASS_NAMES = ['Dysplasia', 'Well', 'Moderate', 'Poor']
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16, trust_remote_code=True)
    model.vision_model = PeftModel.from_pretrained(model.vision_model, os.path.join(SAVE_DIR, "lora_adapter"))

    # CRITICAL FIX: re-enable gradients on LoRA params so the graph is built
    for name, p in model.vision_model.named_parameters():
        if "lora" in name:
            p.requires_grad = True

    model = model.to(DEVICE).eval()
    head = nn.Linear(model.config.vision_config.hidden_size, 4).to(DEVICE, torch.float16)
    head.load_state_dict(torch.load(os.path.join(SAVE_DIR, "lora_head.pth"), weights_only=True))
    head.eval()

    try:
        encoder = model.vision_model.base_model.model.encoder
    except Exception:
        encoder = model.vision_model.encoder
    acts = {}
    def fwd(m, i, o):
        acts['h'] = o[0] if isinstance(o, tuple) else o
    encoder.layers[-1].register_forward_hook(fwd)

    for cls in CLASS_NAMES:
        folder = os.path.join(RAW_PATH, cls)
        files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))][:2]
        for f in files:
            img = Image.open(os.path.join(folder, f)).convert('RGB')
            pv = processor(images=img, return_tensors="pt")["pixel_values"].to(DEVICE, torch.float16)

            model.zero_grad()
            logits = head(model.vision_model(pixel_values=pv).pooler_output)
            pred = logits.argmax(1).item()

            A = acts['h']
            A.retain_grad()
            logits[0, pred].backward()
            G = A.grad

            Af = A.detach().float(); Gf = G.detach().float()
            w = Gf.mean(dim=1, keepdim=True)
            cam = torch.relu((w * Af).sum(-1))[0]
            h = int(cam.shape[0] ** 0.5)
            cam = cam.reshape(h, h).cpu().numpy()
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

            fig, ax = plt.subplots(1, 2, figsize=(12, 6))
            ax[0].imshow(img); ax[0].set_title("Original"); ax[0].axis('off')
            ax[1].imshow(img)
            ax[1].imshow(cam, cmap='jet', alpha=0.5, interpolation='bilinear')
            ax[1].set_title(f"ViT Grad-CAM | true={cls}, pred={CLASS_NAMES[pred]}")
            ax[1].axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"{cls}_{f.split('.')[0]}_gradcam.png"), dpi=150)
            plt.close()
            print(f"Saved explainability for {cls}/{f}")
    print(f"\n✅ Explainability overlays saved to {OUT_DIR}")

if __name__ == "__main__":
    main()