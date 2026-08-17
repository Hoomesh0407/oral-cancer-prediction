import os
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel

MODEL_ID = "google/medsiglip-448"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = ["Dysplasia", "Well", "Moderate", "Poor"]
CLASS_PROMPTS = [
    "oral histopathology image showing dysplasia, abnormal cell growth without invasion",
    "oral histopathology image showing well differentiated squamous cell carcinoma with keratin pearls",
    "oral histopathology image showing moderately differentiated squamous cell carcinoma",
    "oral histopathology image showing poorly differentiated squamous cell carcinoma with high nuclear pleomorphism",
]

def main():
    print("=" * 60)
    print(f"MedSigLIP Zero-Shot Test | Device: {DEVICE}")
    print("=" * 60)
    
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    print("Loading MedSigLIP (this may take a minute to download ~3GB)...")
    # trust_remote_code=True is required for specialized medical models
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_ID, 
        torch_dtype=torch.float16, 
        trust_remote_code=True
    ).to(DEVICE).eval()
    
    if DEVICE == "cuda":
        print(f"✅ Model loaded! VRAM used: {round(torch.cuda.memory_allocated()/1e9, 2)} GB")

    raw = r"E:\OralSenseAI\raw"
    print("\nRunning Zero-Shot Classification on 1 image per class...\n")

    for cls in CLASS_NAMES:
        folder = os.path.join(raw, cls)
        if not os.path.exists(folder):
            print(f"[skip] {folder} not found"); continue
            
        files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        if not files: continue
        
        img_path = os.path.join(folder, files[0])
        img = Image.open(img_path).convert("RGB")
        
        with torch.no_grad():
            # BULLETPROOF METHOD: Process text and image together
            # padding="max_length" is strictly required for SigLIP architectures
            inputs = processor(
                text=CLASS_PROMPTS, 
                images=img, 
                return_tensors="pt", 
                padding="max_length"
            )
            
            # Move all tensors to GPU safely
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            
            # Cast pixel_values to float16 to match the model and save VRAM
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
            
            # Standard forward pass (avoids missing get_*_features errors)
            outputs = model(**inputs)
            
            # logits_per_image shape: (1, num_texts)
            logits = outputs.logits_per_image
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            
        pred_idx = probs.argmax().item()
        pred = CLASS_NAMES[pred_idx]
        
        print(f"True Class: {cls:<10} -> MedSigLIP Prediction: {pred}")
        for n, p in zip(CLASS_NAMES, probs):
            print(f"    {n:<10} {p.item() * 100:6.2f}%")
        print("-" * 40)

    print("\n✅ Zero-shot test complete!")

if __name__ == "__main__":
    main()