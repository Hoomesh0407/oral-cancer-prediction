import os
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel
from tqdm import tqdm

SOURCE_AUG_PATH = r"E:\OralSenseAI\raw_augmented"
SAVE_DIR = r"E:\OralSenseAI_MedSigLIP\models"
os.makedirs(SAVE_DIR, exist_ok=True)

MODEL_ID = "google/medsiglip-448"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = ['Dysplasia', 'Well', 'Moderate', 'Poor']
CLASS_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}

def main():
    print("="*60)
    print("MedSigLIP Feature Extraction (Fixed Output Unpacking)")
    print(f"Reading from: {SOURCE_AUG_PATH}")
    print(f"Device: {DEVICE}")
    print("="*60)

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16, trust_remote_code=True).to(DEVICE).eval()
    
    all_embeddings = []
    all_labels = []
    error_count = 0
    
    for class_name in CLASS_NAMES:
        folder = os.path.join(SOURCE_AUG_PATH, class_name)
        if not os.path.exists(folder):
            print(f"Warning: {folder} not found!")
            continue
            
        files = [f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"\nProcessing {class_name} ({len(files)} images)...")
        
        for img_name in tqdm(files, desc=class_name):
            img_path = os.path.join(folder, img_name)
            try:
                img = Image.open(img_path).convert('RGB')
                
                inputs = processor(images=img, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(DEVICE, dtype=torch.float16)
                
                with torch.no_grad():
                    # 1. Get the raw output from the model
                    if hasattr(model, "get_image_features"):
                        raw_out = model.get_image_features(pixel_values=pixel_values)
                    else:
                        raw_out = model(pixel_values=pixel_values)
                    
                    # 2. CRITICAL FIX: Unpack the BaseModelOutputWithPooling object
                    if isinstance(raw_out, torch.Tensor):
                        image_features = raw_out
                    elif hasattr(raw_out, "pooler_output") and raw_out.pooler_output is not None:
                        image_features = raw_out.pooler_output
                    elif hasattr(raw_out, "image_embeds") and raw_out.image_embeds is not None:
                        image_features = raw_out.image_embeds
                    elif hasattr(raw_out, "last_hidden_state"):
                        image_features = raw_out.last_hidden_state[:, 0, :]
                    else:
                        raise TypeError(f"Cannot extract tensor from {type(raw_out)}")
                        
                    # 3. Normalize
                    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
                    
                all_embeddings.append(image_features.squeeze(0).cpu().float())
                all_labels.append(CLASS_MAP[class_name])
                
            except Exception as e:
                error_count += 1
                if error_count <= 3:
                    print(f"\n[Error on {img_name}]: {e}")
                
    print(f"\nExtraction complete!")
    print(f"Total successful embeddings: {len(all_embeddings)}")
    print(f"Total skipped/errors: {error_count}")
    
    if len(all_embeddings) == 0:
        print("ERROR: No embeddings were extracted.")
        return

    emb_tensor = torch.stack(all_embeddings)
    lab_tensor = torch.tensor(all_labels, dtype=torch.long)
    
    torch.save(emb_tensor, os.path.join(SAVE_DIR, "medsiglip_embeddings.pth"))
    torch.save(lab_tensor, os.path.join(SAVE_DIR, "medsiglip_labels.pth"))
    
    print(f"✅ Saved embeddings to {SAVE_DIR}")

if __name__ == "__main__":
    main()