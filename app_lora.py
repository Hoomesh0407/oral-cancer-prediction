import os
import io
import base64
import json
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from PIL import Image
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm

try:
    from scipy.ndimage import gaussian_filter
except Exception:
    gaussian_filter = None

from transformers import AutoProcessor, AutoModel
from peft import PeftModel

BASE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(BASE, "static")

AUG = r"E:\OralSenseAI\raw_augmented"
MODELS = os.path.join(BASE, "models")

MODEL_ID = "google/medsiglip-448"

ADAPTER = os.path.join(MODELS, "lora_adapter_3class")
HEAD_W = os.path.join(MODELS, "lora_head_3class.pth")
EMB = os.path.join(MODELS, "lora_medsiglip_3class_embeddings.pth")

HIST = os.path.join(BASE, "prototype_history.json")

CLASS_NAMES = ["Well", "Moderate", "Poor"]
CLASS_MAP = {n: i for i, n in enumerate(CLASS_NAMES)}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

IMG_EXTS = (".png", ".jpg", ".jpeg")


def load_tensor(path):
    try:
        return torch.load(path, map_location=DEVICE, weights_only=True)
    except Exception:
        return torch.load(path, map_location=DEVICE)


for p in [ADAPTER, HEAD_W, EMB]:
    if not os.path.exists(p):
        raise RuntimeError("Missing required file: " + p)

app = FastAPI(title="MedSigLIP LoRA 3-Class Prototype")

if os.path.isdir(STATIC):
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

print("Loading MedSigLIP + LoRA — 3 CLASS ONLY...")

processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

model = AutoModel.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
    trust_remote_code=True
)

model.vision_model = PeftModel.from_pretrained(model.vision_model, ADAPTER)

for n, p in model.vision_model.named_parameters():
    if "lora" in n:
        p.requires_grad = True

try:
    model.vision_model.enable_input_require_grads()
except Exception:
    pass

model = model.to(DEVICE).eval()

vc = getattr(model.config, "vision_config", None)
hidden_size = getattr(vc, "hidden_size", 1152) if vc is not None else 1152

head = nn.Linear(hidden_size, 3).to(DEVICE, DTYPE)
head.load_state_dict(load_tensor(HEAD_W))
head.eval()

items = []

for c in CLASS_NAMES:
    fo = os.path.join(AUG, c)
    if not os.path.isdir(fo):
        continue

    for f in sorted(os.listdir(fo)):
        if f.lower().endswith(IMG_EXTS):
            items.append((os.path.join(fo, f), CLASS_MAP[c]))

emb_matrix = load_tensor(EMB).float().to(DEVICE)
emb_matrix = F.normalize(emb_matrix, dim=1)

if len(items) != emb_matrix.shape[0]:
    print("WARNING: reference image count mismatch. Similar cases disabled.")
    items = []
    emb_matrix = None

print("Ready on", DEVICE, "|", len(items), "reference cases")


def clean_tissue(img):
    w, h = img.size

    if w < 50 or h < 50:
        return img.convert("RGB")

    left = int(w * 0.04)
    top = int(h * 0.04)
    right = int(w * 0.96)
    bottom = int(h * 0.90)

    if right <= left or bottom <= top:
        return img.convert("RGB")

    return img.crop((left, top, right, bottom)).convert("RGB")


def b64(img, q=88):
    img = img.convert("RGB")
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    return base64.b64encode(b.getvalue()).decode()


def rel(c):
    if c >= 0.90:
        return {"level": "High", "color": "#059669"}

    if c >= 0.75:
        return {"level": "Good", "color": "#0284c7"}

    if c >= 0.60:
        return {"level": "Moderate", "color": "#d97706"}

    return {"level": "Low", "color": "#dc2626"}


def prog(p):
    P = {
        "Well": {
            "current": "Well Differentiated (Grade 1)",
            "stages": [
                {"name": "Well Differentiation", "desc": "Closer to normal tissue pattern", "risk": "Lower"},
                {"name": "Local Monitoring", "desc": "Structured follow-up needed", "risk": "Moderate"},
                {"name": "Planned Management", "desc": "Treatment as advised by specialist", "risk": "Moderate"}
            ]
        },
        "Moderate": {
            "current": "Moderately Differentiated (Grade 2)",
            "stages": [
                {"name": "Moderate Differentiation", "desc": "Intermediate abnormality", "risk": "Moderate"},
                {"name": "Local Invasion Risk", "desc": "Possible spread to nearby tissues", "risk": "High"},
                {"name": "Active Treatment Needed", "desc": "Specialist-led care recommended", "risk": "High"}
            ]
        },
        "Poor": {
            "current": "Poorly Differentiated (Grade 3)",
            "stages": [
                {"name": "Poor Differentiation", "desc": "Highly abnormal cellular pattern", "risk": "High"},
                {"name": "Invasion Risk", "desc": "Higher chance of aggressive behaviour", "risk": "Very High"},
                {"name": "Urgent Specialist Care", "desc": "Prompt multidisciplinary review needed", "risk": "Critical"}
            ]
        }
    }

    return P.get(p, P["Moderate"])


def report(p, conf, tier="free"):
    base = {
        "Well": (
            "AI-assisted analysis classifies this slide as Well Differentiated (Grade 1) with confidence %.1f%%. "
            "The tissue pattern appears closer to organized architecture, suggesting a comparatively favourable profile. "
            "Specialist confirmation is still required." % (conf * 100),
            ["IHC panel as advised", "Imaging if clinically indicated", "Complete blood count", "Specialist oral pathology review"],
            "Head & Neck Specialist / Oral Pathologist"
        ),
        "Moderate": (
            "AI-assisted analysis classifies this slide as Moderately Differentiated (Grade 2) with confidence %.1f%%. "
            "The slide shows intermediate architectural disturbance and requires prompt specialist correlation. "
            "This is not a final diagnosis." % (conf * 100),
            ["PET-CT or regional imaging if advised", "Neck ultrasound", "IHC review", "Multidisciplinary consultation"],
            "Multidisciplinary Head & Neck Oncology Team"
        ),
        "Poor": (
            "AI-assisted analysis classifies this slide as Poorly Differentiated (Grade 3) with confidence %.1f%%. "
            "The pattern suggests high-grade abnormality and urgent specialist review is strongly recommended. "
            "This is not a final diagnosis." % (conf * 100),
            ["Advanced imaging", "Molecular profiling if advised", "Comprehensive lymph node evaluation", "Tumour board review"],
            "Head & Neck Surgical Oncologist + Medical Oncologist"
        )
    }

    s, t, sp = base.get(p, base["Moderate"])

    res = {
        "executive_summary": s,
        "next_tests": t,
        "specialist": sp
    }

    res["histopathological_findings"] = [
        "Cellular architecture evaluated by AI model",
        "Nuclear pattern and tissue organization assessed",
        "Keratinization-related features considered where visible",
        "Stromal pattern reviewed",
        "Findings correlated with predicted grade category"
    ]

    sev = "Low" if p == "Well" else ("Moderate-High" if p == "Moderate" else "High")

    res["tumor_severity"] = sev + " based on AI-predicted differentiation pattern."

    res["treatment_support"] = (
        "Management should be decided by a qualified specialist team. "
        "Supportive care, imaging, pathology review and clinical correlation may be required."
    )

    res["nutrition"] = [
        "Balanced diet with adequate protein",
        "Soft foods if oral discomfort is present",
        "Avoid tobacco and alcohol completely",
        "Maintain hydration"
    ]

    res["lifestyle"] = [
        "Avoid irritants such as tobacco, betel nut and alcohol",
        "Maintain gentle oral hygiene",
        "Ensure adequate sleep",
        "Attend follow-up appointments regularly"
    ]

    res["follow_up"] = [
        "Specialist clinical review",
        "Repeat imaging if advised",
        "Monitoring of symptoms",
        "Nutritional and psychological support as needed"
    ]

    return res


def critical_points(cam, k=3):
    pts = []
    c = cam.copy()

    h = cam.shape[0]
    win = max(3, h // 8)

    for _ in range(k):
        idx = np.unravel_index(np.argmax(c), c.shape)
        v = float(c[idx])

        if v < 0.45:
            break

        y, x = idx

        pts.append({
            "x": float((x + 0.5) / c.shape[1]),
            "y": float((y + 0.5) / c.shape[0]),
            "score": v
        })

        y0 = max(0, y - win)
        y1 = min(c.shape[0], y + win + 1)
        x0 = max(0, x - win)
        x1 = min(c.shape[1], x + win + 1)

        c[y0:y1, x0:x1] = 0

    return pts


def get_encoder_layers():
    vm = model.vision_model

    if hasattr(vm, "base_model"):
        bm = vm.base_model
        if hasattr(bm, "model"):
            vm = bm.model
        else:
            vm = bm

    if hasattr(vm, "encoder"):
        enc = vm.encoder
    elif hasattr(vm, "layers"):
        enc = vm
    else:
        raise RuntimeError("Cannot find encoder layers")

    if hasattr(enc, "layers"):
        return enc.layers

    return enc


def vision_forward(pv):
    out = model.vision_model(pixel_values=pv)

    if getattr(out, "pooler_output", None) is not None:
        return out.pooler_output

    if getattr(out, "image_embeds", None) is not None:
        return out.image_embeds

    if getattr(out, "last_hidden_state", None) is not None:
        return out.last_hidden_state.mean(dim=1)

    raise RuntimeError("Cannot extract vision features")


def gradcam(img):
    layers = get_encoder_layers()
    last = layers[-1]

    acts = {}
    grads = {}

    def fh(m, i, o):
        acts["h"] = o[0] if isinstance(o, tuple) else o

    def bh(m, gi, go):
        grads["g"] = go[0] if isinstance(go, tuple) else go

    h1 = last.register_forward_hook(fh)

    try:
        h2 = last.register_full_backward_hook(bh)
    except Exception:
        h2 = last.register_backward_hook(bh)

    try:
        pv = processor(images=img, return_tensors="pt")["pixel_values"].to(DEVICE, DTYPE)

        model.zero_grad()

        logits = head(vision_forward(pv)).float()
        pred = int(logits.argmax(1).item())

        A = acts.get("h")

        if A is None:
            raise RuntimeError("No activation captured")

        A.retain_grad()

        logits[0, pred].backward()

        G = getattr(A, "grad", None) or grads.get("g")

        if G is None:
            raise RuntimeError("No gradient captured")

        Af = A.detach().float()
        Gf = G.detach().float()

        if Af.dim() == 3:
            w = Gf.mean(dim=1, keepdim=True)
            cam = torch.relu((w * Af).sum(-1))[0]
        elif Af.dim() == 2:
            cam = torch.relu((Af * Gf).sum(-1))[0]
        else:
            cam = Af.mean(dim=1).squeeze(0)

        cam = cam.cpu().numpy().astype(np.float32)

        seq = cam.shape[0]
        side = int(round(np.sqrt(seq)))

        if side * side == seq:
            cam = cam.reshape(side, side)
        else:
            side = 32
            cam = np.resize(cam, side * side).reshape(side, side)

        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        if gaussian_filter is not None:
            cam = gaussian_filter(cam, sigma=1.0)
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        pts = critical_points(cam)

        base_img = img.convert("RGB").resize((512, 512))

        heat_big = Image.fromarray((cm.jet(cam)[:, :, :3] * 255).astype(np.uint8)).convert("RGB")
        heat_big = heat_big.resize((512, 512), Image.BICUBIC)

        arr = np.array(base_img).astype(np.float32) / 255.0
        heat = np.array(heat_big).astype(np.float32) / 255.0

        hq = np.clip(0.45 * arr + 0.55 * heat, 0, 1)

        small_img = img.convert("RGB").resize((224, 224))
        heat_small = heat_big.resize((224, 224))

        std = np.clip(
            0.5 * np.array(small_img).astype(np.float32) / 255.0 +
            0.5 * np.array(heat_small).astype(np.float32) / 255.0,
            0, 1
        )

        return (
            pred,
            b64(Image.fromarray((std * 255).astype(np.uint8))),
            b64(Image.fromarray((hq * 255).astype(np.uint8))),
            pts
        )

    finally:
        h1.remove()
        h2.remove()


def safe_text(t):
    return str(t).encode("latin-1", "replace").decode("latin-1")


@app.get("/")
async def home():
    idx = os.path.join(BASE, "index.html")

    if os.path.exists(idx):
        return FileResponse(idx)

    return {"status": "MedSigLIP LoRA 3-Class API running"}


@app.get("/doctor")
async def doctor():
    return await home()


@app.get("/premium")
async def premium():
    return await home()


@app.get("/timeline")
async def timeline():
    if os.path.exists(HIST):
        try:
            return json.load(open(HIST))
        except Exception:
            pass

    return []


@app.post("/predict")
async def predict(file: UploadFile = File(...), tier: str = Form("free")):
    try:
        raw = await file.read()

        img = clean_tissue(Image.open(io.BytesIO(raw)).convert("RGB"))

        pv = processor(images=img, return_tensors="pt")["pixel_values"].to(DEVICE, DTYPE)

        with torch.no_grad():
            pool = vision_forward(pv)
            logits = head(pool).float()
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        pred = int(np.argmax(probs))

        try:
            _, cam_b64, hq_b64, pts = gradcam(img)
        except Exception as e:
            print("Grad-CAM fallback:", e)
            cam_b64 = b64(img.resize((224, 224)))
            hq_b64 = b64(img.resize((512, 512)))
            pts = []

        similar = []

        if emb_matrix is not None:
            e = F.normalize(pool.float(), dim=1)
            sims = (e @ emb_matrix.T).squeeze(0)

            order = torch.argsort(sims, descending=True)[:3]

            for idx in order:
                idx = int(idx)

                if idx >= len(items):
                    continue

                pth, lab = items[idx]

                try:
                    im = clean_tissue(Image.open(pth).convert("RGB"))
                    im.thumbnail((200, 200))

                    similar.append({
                        "label": CLASS_NAMES[lab],
                        "similarity": float(sims[idx]),
                        "image": b64(im, 80)
                    })
                except Exception:
                    pass

        conf = float(probs[pred])

        rec = {
            "timestamp": datetime.now().isoformat(),
            "prediction": CLASS_NAMES[pred],
            "confidence": conf
        }

        hist = []

        if os.path.exists(HIST):
            try:
                hist = json.load(open(HIST))
            except Exception:
                hist = []

        hist.insert(0, rec)

        json.dump(hist[:30], open(HIST, "w"))

        return {
            "prediction": CLASS_NAMES[pred],
            "confidence": conf,
            "reliability": rel(conf),
            "probs": {CLASS_NAMES[i]: float(probs[i]) for i in range(3)},
            "original": b64(img),
            "gradcam": cam_b64,
            "gradcam_hq": hq_b64,
            "critical_points": pts,
            "similar": similar,
            "progression": prog(CLASS_NAMES[pred]),
            "report": report(CLASS_NAMES[pred], conf, tier)
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/download_report")
async def download_report(payload: str = Form(...)):
    try:
        from fpdf import FPDF
    except Exception:
        return JSONResponse(status_code=500, content={"error": "fpdf not installed"})

    class BPDF(FPDF):
        def header(self):
            self.set_draw_color(15, 118, 110)
            self.set_line_width(0.8)
            self.rect(6, 6, self.w - 12, self.h - 12)

        def footer(self):
            self.set_y(-12)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(130, 140, 150)
            self.cell(
                0, 6,
                "AI-assisted research prototype. NOT a definitive medical diagnosis. | Page " + str(self.page_no()),
                align="C"
            )

    def T(size, style="", r=60, g=60, b=60):
        pdf.set_x(12)
        pdf.set_font("Helvetica", style, size)
        pdf.set_text_color(r, g, b)

    def para(txt, size=10, style="", r=60, g=60, b=60, lh=6):
        T(size, style, r, g, b)
        pdf.multi_cell(0, lh, safe_text(txt), align="J")
        pdf.ln(1)

    def bullets(arr):
        T(10, "", 60, 60, 60)

        for it in arr:
            pdf.set_x(12)
            pdf.multi_cell(0, 6, safe_text("- " + str(it)), align="J")

    def add_image_b64(data, w=90):
        if not data:
            return

        try:
            raw = base64.b64decode(data)

            im = Image.open(io.BytesIO(raw)).convert("RGB")

            iw, ih = im.size
            h = w * ih / max(iw, 1)

            if pdf.get_y() + h > pdf.h - 22:
                pdf.add_page()

            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=90)

            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as t:
                t.write(buf.getvalue())
                tp = t.name

            pdf.set_x(12)
            pdf.image(tp, x=12, w=w)
            pdf.set_y(pdf.get_y() + h + 4)

            os.remove(tp)

        except Exception:
            pass

    try:
        d = json.loads(payload)
        rep = d.get("report", {}) or {}

        pdf = BPDF()
        pdf.set_auto_page_break(auto=True, margin=18)
        pdf.add_page()

        T(15, "B", 14, 116, 144)
        pdf.multi_cell(0, 8, safe_text("MedSigLIP + LoRA - 3-Class Clinical Report"), align="J")

        T(10)
        pdf.multi_cell(0, 6, safe_text("Generated: " + datetime.now().strftime("%d %b %Y, %I:%M %p")), align="J")

        T(10, "B")
        pdf.multi_cell(0, 6, safe_text("Mentor: Dr. Ramya"), align="J")

        pdf.ln(2)

        para(
            "Prediction: " + str(d.get("prediction", "-")) +
            " | Confidence: " + ("%.1f%%" % (float(d.get("confidence", 0)) * 100)) +
            " | Reliability: " + str((d.get("reliability") or {}).get("level", "-")),
            10, "B"
        )

        sections = [
            ("executive_summary", "Executive Summary"),
            ("histopathological_findings", "Histopathological Findings"),
            ("tumor_severity", "Severity Assessment"),
            ("next_tests", "Suggested Next Tests"),
            ("specialist", "Recommended Specialist"),
            ("treatment_support", "Treatment Support"),
            ("nutrition", "Nutrition"),
            ("lifestyle", "Lifestyle"),
            ("follow_up", "Follow-up")
        ]

        for sec, title in sections:
            if sec not in rep:
                continue

            if pdf.get_y() > pdf.h - 35:
                pdf.add_page()

            pdf.ln(1)

            T(12, "B", 14, 116, 144)
            pdf.multi_cell(0, 7, safe_text(title), align="J")

            val = rep[sec]

            if isinstance(val, list):
                bullets(val)
            else:
                para(str(val))

        if pdf.get_y() > pdf.h - 80:
            pdf.add_page()

        pdf.ln(1)

        T(12, "B", 14, 116, 144)
        pdf.multi_cell(0, 7, "Images")

        add_image_b64(d.get("original"), w=80)
        add_image_b64(d.get("gradcam_hq") or d.get("gradcam"), w=80)

        pdf.ln(2)

        pdf.set_fill_color(252, 238, 238)
        pdf.set_draw_color(214, 66, 66)
        pdf.set_text_color(150, 30, 30)

        T(11, "B", 150, 30, 30)
        pdf.cell(0, 8, " IMPORTANT DISCLAIMER", border=1, fill=True)
        pdf.ln(8)

        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(150, 30, 30)
        pdf.set_x(12)

        pdf.multi_cell(
            0, 6,
            safe_text("AI-assisted research prototype. NOT a final medical diagnosis. Consult a qualified pathologist or oncologist."),
            align="J"
        )

        try:
            out = pdf.output(dest="S")

            if isinstance(out, str):
                out = out.encode("latin-1", "ignore")

            return StreamingResponse(
                io.BytesIO(bytes(out)),
                media_type="application/pdf",
                headers={"Content-Disposition": "attachment; filename=OralSenseAI_LoRA_3class_Report.pdf"}
            )

        except Exception:
            buf = io.BytesIO()
            pdf.output(buf)
            buf.seek(0)

            return StreamingResponse(
                buf,
                media_type="application/pdf",
                headers={"Content-Disposition": "attachment; filename=OralSenseAI_LoRA_3class_Report.pdf"}
            )

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)