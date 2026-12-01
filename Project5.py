# ═══════════════════════════════════════════════════════════════════════
#  AeroVision AI  -  Bird vs Drone Classifier
#  Upload an image  ->  "IT IS A BIRD"  or  "IT IS A DRONE"
#
#  Run:   streamlit run Project5_bird_drone.py
#
#  Optional: use a local dataset instead of Hugging Face
#     Windows : set AEROVISION_DATA_DIR=C:\path\to\dataset
#     Linux/Mac: export AEROVISION_DATA_DIR=/path/to/dataset
#  The folder only needs sub-folders named "bird" and "drone" somewhere
#  inside it (optionally inside train/ and valid/).
# ═══════════════════════════════════════════════════════════════════════

import io
import os
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import streamlit as st
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision import models
from sklearn.metrics import confusion_matrix, classification_report
from huggingface_hub import snapshot_download

# ─────────────────────────────────────────
#  PAGE CONFIG  (must be the first st call)
# ─────────────────────────────────────────
st.set_page_config(page_title="AeroVision AI", page_icon="🛸",
                   layout="wide", initial_sidebar_state="expanded")

# ─────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────
HF_REPO_ID      = "Monkey-1-Luffy/bigdata"
CLASSES         = ["bird", "drone"]                 # index 0 = bird, 1 = drone
CLASS_ALIASES   = {"bird": 0, "birds": 0, "drone": 1, "drones": 1, "uav": 1}
IMG_EXT         = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TRAIN_NAMES     = {"train", "training"}
VAL_NAMES       = {"valid", "val", "validation"}
CHECKPOINT_PATH = "aerovision_bird_drone.pth"
HISTORY_PATH    = "aerovision_history.json"
SEED            = 42

DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"                      # mixed precision only on GPU
# Worker processes are unreliable inside Streamlit: Python 3.14 defaults to 'forkserver',
# which cannot import classes defined in a Streamlit script, and cloud hosts have few CPUs.
# 0 = load images in the main process (safest). Override: AEROVISION_WORKERS=2
NUM_WORKERS = int(os.environ.get("AEROVISION_WORKERS", "0"))

EMOJI = {"bird": "🐦", "drone": "🛸"}

# ─────────────────────────────────────────
#  STYLE  (dark aviation theme)
# ─────────────────────────────────────────
st.markdown("""
<style>
:root { --bg:#050a14; --panel:#0b1628; --border:#1a3a5c; --accent:#00d4ff;
        --accent2:#ff6b2b; --ok:#00ff88; --text:#c8dff0; --muted:#4a7090; }
html, body, [class*="css"] { background-color: var(--bg) !important; color: var(--text) !important; }
section[data-testid="stSidebar"] { background: var(--panel) !important; border-right:1px solid var(--border); }
h1,h2,h3 { letter-spacing:.05em; }
h1 { color: var(--accent) !important; } h2 { color: var(--text) !important; } h3 { color: var(--accent2) !important; }
.stButton > button { background: linear-gradient(135deg,#003d66,#005a8f) !important; color: var(--accent) !important;
    border:1px solid var(--accent) !important; border-radius:4px !important; }
.stButton > button:hover { box-shadow: 0 0 12px var(--accent) !important; }
.hud { background: linear-gradient(90deg,#001f3d,#003366); border:1px solid var(--border);
       border-radius:6px; padding:1rem 1.5rem; margin-bottom:1.2rem; }
.hud-title { font-size:1.5rem; color: var(--accent); letter-spacing:.12em; font-weight:700; }
.hud-sub { font-size:.75rem; color: var(--muted); margin-top:.3rem; }
.result { background: var(--panel); border:2px solid var(--border); border-radius:10px;
          padding:1.6rem 1rem; text-align:center; }
.result .verdict { font-size:2.1rem; font-weight:800; letter-spacing:.06em; }
.result .conf { font-size:1.1rem; margin-top:.4rem; }
.result.bird  { border-color:#00ff88; } .result.bird  .verdict { color:#00ff88; }
.result.drone { border-color:#ff6b2b; } .result.drone .verdict { color:#ff6b2b; }
.result.unsure{ border-color:#ffd000; } .result.unsure .verdict { color:#ffd000; }
.badge { font-size:.7rem; padding:3px 10px; border-radius:20px; border:1px solid; }
.b-gpu { color:#00ff88; border-color:#00ff88; } .b-cpu { color:#ff3b5c; border-color:#ff3b5c; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  TRANSFORMS
# ─────────────────────────────────────────
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])   # ImageNet stats

train_tf = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    T.ToTensor(), NORM,
])
val_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), NORM])

# ─────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────
for k, v in {"model_obj": None, "arch": None,
             "train_loss": [], "val_loss": [], "val_acc": []}.items():
    st.session_state.setdefault(k, v)


# ═════════════════════════════════════════
#  DATA
# ═════════════════════════════════════════
@st.cache_resource(show_spinner="Downloading dataset from Hugging Face ...")
def get_dataset_root():
    """Local override -> else download the HF dataset snapshot (cached)."""
    local = os.environ.get("AEROVISION_DATA_DIR")
    if local:
        return str(Path(local))
    return str(snapshot_download(repo_id=HF_REPO_ID, repo_type="dataset"))


def index_images(root):
    """
    Walk the dataset and keep ONLY bird / drone images.
    The class comes from the nearest folder named bird/drone (or birds/drones),
    the split from any folder named train / valid / val.
    Returns a list of (path, label_index, split_name).
    """
    root = Path(root)
    samples = []
    for p in root.rglob("*"):
        if p.suffix.lower() not in IMG_EXT or not p.is_file():
            continue
        parts = [x.lower() for x in p.relative_to(root).parts[:-1]]
        label = next((CLASS_ALIASES[x] for x in reversed(parts) if x in CLASS_ALIASES), None)
        if label is None:
            continue                              # airplane, helicopter, etc. are ignored
        split = "other"
        for x in parts:
            if x in TRAIN_NAMES:
                split = "train"
            elif x in VAL_NAMES:
                split = "valid"
        samples.append((str(p), label, split))
    return samples


def make_splits(samples, val_frac=0.2):
    """Use the dataset's own train/valid folders if both exist, else stratified 80/20."""
    train = [(p, y) for p, y, s in samples if s == "train"]
    val   = [(p, y) for p, y, s in samples if s == "valid"]
    if train and val:
        return train, val
    rng = np.random.RandomState(SEED)
    tr, va = [], []
    for c in range(len(CLASSES)):
        items = [(p, y) for p, y, _ in samples if y == c]
        rng.shuffle(items)
        k = int(len(items) * (1 - val_frac))
        tr += items[:k]
        va += items[k:]
    return tr, va


@st.cache_resource(show_spinner="Indexing images ...")
def get_data():
    samples = index_images(get_dataset_root())
    counts = {c: sum(1 for _, y, _ in samples if y == i) for i, c in enumerate(CLASSES)}
    if min(counts.values()) < 2:
        raise ValueError(f"Need images in both 'bird' and 'drone' folders. Found: {counts}")
    train_items, val_items = make_splits(samples)
    return train_items, val_items


def load_rgb(path):
    """Open an image as RGB. draft() makes big JPEGs decode fast and with little memory."""
    img = Image.open(path)
    img.draft("RGB", (448, 448))              # no-op for non-JPEG formats
    return img.convert("RGB")


class ImgDataset(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        last_err = None
        for j in range(10):                   # skip a few corrupt files, then give up
            path, y = self.items[(i + j) % len(self.items)]
            try:
                img = load_rgb(path)
            except (OSError, ValueError) as e:        # unreadable / corrupt image only
                last_err = f"{path}: {type(e).__name__}: {e}"
                continue
            return self.tf(img), y            # transform errors are NOT hidden
        raise RuntimeError(f"10 unreadable images in a row. Last: {last_err}")


def check_samples(items, n=12):
    """Pre-flight: load a few images in the main process and report the REAL errors."""
    rng = np.random.RandomState(0)
    pick = rng.choice(len(items), size=min(n, len(items)), replace=False)
    bad = []
    for k in pick:
        path, _ = items[k]
        try:
            val_tf(load_rgb(path))
        except Exception as e:
            bad.append((path, f"{type(e).__name__}: {e}"))
    return len(pick), bad


def make_loaders(train_items, val_items, batch_size):
    pin = DEVICE.type == "cuda"
    kw = dict(batch_size=batch_size, num_workers=NUM_WORKERS, pin_memory=pin,
              persistent_workers=NUM_WORKERS > 0)
    return (DataLoader(ImgDataset(train_items, train_tf), shuffle=True,  **kw),
            DataLoader(ImgDataset(val_items,   val_tf),   shuffle=False, **kw))


def make_val_loader(val_items, batch_size):
    return DataLoader(ImgDataset(val_items, val_tf), batch_size=batch_size, shuffle=False,
                      num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda",
                      persistent_workers=NUM_WORKERS > 0)


# ═════════════════════════════════════════
#  MODEL
# ═════════════════════════════════════════
def build_model(arch, unfreeze_all=False, pretrained=True):
    """Pretrained backbone + new 2-class head (bird / drone)."""
    w = "DEFAULT" if pretrained else None

    def make(fn):
        try:
            return fn(weights=w)
        except Exception as e:                    # e.g. no internet for the weights
            st.warning(f"Could not load pretrained weights ({e}). Using random init.")
            return fn(weights=None)

    n = len(CLASSES)
    if arch == "ResNet-18":
        m = make(models.resnet18)
        head = lambda: setattr(m, "fc", nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n)))
    elif arch == "ResNet-50":
        m = make(models.resnet50)
        head = lambda: setattr(m, "fc", nn.Sequential(
            nn.Dropout(0.4), nn.Linear(m.fc.in_features, 256), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(256, n)))
    elif arch == "EfficientNet-B0":
        m = make(models.efficientnet_b0)
        head = lambda: setattr(m, "classifier", nn.Sequential(
            nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, n)))
    elif arch == "MobileNetV3-Large":
        m = make(models.mobilenet_v3_large)
        head = lambda: m.classifier.__setitem__(3, nn.Linear(m.classifier[3].in_features, n))
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    if not unfreeze_all:                          # freeze backbone first ...
        for p in m.parameters():
            p.requires_grad = False
    head()                                        # ... then add a fresh, trainable head
    return m.to(DEVICE)


def checkpoint_bytes(model, arch):
    buf = io.BytesIO()
    torch.save({"model_state": model.state_dict(), "arch": arch, "classes": CLASSES}, buf)
    return buf.getvalue()


def load_checkpoint(file_or_path):
    ckpt = torch.load(file_or_path, map_location=DEVICE)
    arch = ckpt.get("arch", "ResNet-18")
    model = build_model(arch, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, arch


# Auto-load a previously saved model so predictions work right away
if st.session_state.model_obj is None and os.path.exists(CHECKPOINT_PATH):
    try:
        m, a = load_checkpoint(CHECKPOINT_PATH)
        st.session_state.model_obj, st.session_state.arch = m, a
    except Exception as e:
        st.sidebar.warning(f"Saved checkpoint could not be loaded: {e}")


# ═════════════════════════════════════════
#  TRAINING / EVALUATION / PREDICTION
# ═════════════════════════════════════════
def dark_fig(ncols=1, w=8, h=3):
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), facecolor="#050a14")
    axes = np.atleast_1d(axes)
    for ax in axes:
        ax.set_facecolor("#0b1628")
        ax.tick_params(colors="#7fa3c2")
        for sp in ax.spines.values():
            sp.set_color("#1a3a5c")
    return fig, axes


def train_model(model, arch, train_loader, val_loader, train_items,
                epochs, lr, use_scheduler):
    # Class weights keep training fair if one class has more images
    counts = np.bincount([y for _, y in train_items], minlength=len(CLASSES)).astype(float)
    weights = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)),
                           dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if use_scheduler else None

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    except (AttributeError, TypeError):           # older PyTorch
        scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc, best_state = -1.0, None
    bar, status, chart = st.progress(0.0), st.empty(), st.empty()
    total = len(train_loader) * epochs

    for ep in range(epochs):
        model.train()
        run = 0.0
        for bi, (x, y) in enumerate(train_loader):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            run += loss.item()
            bar.progress(min(1.0, (ep * len(train_loader) + bi + 1) / total))
        tr_loss = run / max(1, len(train_loader))

        model.eval()
        v_loss, correct, n = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                    out = model(x)
                    v_loss += criterion(out, y).item()
                correct += (out.argmax(1) == y).sum().item()
                n += y.size(0)
        v_loss /= max(1, len(val_loader))
        v_acc = 100.0 * correct / max(1, n)

        if scheduler:
            scheduler.step()
        hist["train_loss"].append(tr_loss)
        hist["val_loss"].append(v_loss)
        hist["val_acc"].append(v_acc)

        if v_acc > best_acc:                      # remember the best epoch
            best_acc = v_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        status.markdown(f"**Epoch {ep + 1}/{epochs}** | train loss `{tr_loss:.4f}` | "
                        f"val loss `{v_loss:.4f}` | val acc `{v_acc:.2f}%` | "
                        f"lr `{optimizer.param_groups[0]['lr']:.2e}`")
        fig, ax = dark_fig(2, 10, 3)
        e = range(1, ep + 2)
        ax[0].plot(e, hist["train_loss"], color="#ff6b2b", lw=2, label="Train")
        ax[0].plot(e, hist["val_loss"], color="#00d4ff", lw=2, label="Val")
        ax[0].set_title("Loss", color="#c8dff0")
        ax[0].legend(framealpha=0, labelcolor="#c8dff0", fontsize=8)
        ax[1].plot(e, hist["val_acc"], color="#00ff88", lw=2)
        ax[1].set_title("Validation accuracy (%)", color="#c8dff0")
        ax[1].set_ylim(0, 100)
        plt.tight_layout()
        chart.pyplot(fig)
        plt.close(fig)

    if best_state is not None:
        model.load_state_dict(best_state)         # restore the best epoch
    model.eval()
    bar.progress(1.0)
    st.session_state.train_loss, st.session_state.val_loss, st.session_state.val_acc = \
        hist["train_loss"], hist["val_loss"], hist["val_acc"]
    with open(HISTORY_PATH, "w") as f:
        json.dump(hist, f)
    return model, best_acc


def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                out = model(x.to(DEVICE))
            preds += out.argmax(1).cpu().tolist()
            labels += y.tolist()
    return (confusion_matrix(labels, preds, labels=[0, 1]),
            classification_report(labels, preds, labels=[0, 1],
                                  target_names=CLASSES, output_dict=True, zero_division=0))


def predict(model, img):
    """Returns (class_index, confidence, [p_bird, p_drone])."""
    x = val_tf(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    model.eval()
    with torch.no_grad():
        with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
            out = model(x)
        probs = F.softmax(out.float()[0], dim=0).cpu().numpy()
    idx = int(probs.argmax())
    return idx, float(probs[idx]), probs


def verdict_html(idx, conf, threshold):
    name = CLASSES[idx]
    if conf < threshold:
        return (f'<div class="result unsure"><div class="verdict">🤔 NOT SURE</div>'
                f'<div class="conf">Looks slightly more like a {name} ({conf:.1%}) - '
                f'below the {threshold:.0%} confidence limit</div></div>')
    return (f'<div class="result {name}"><div class="verdict">{EMOJI[name]} IT IS A {name.upper()}</div>'
            f'<div class="conf">{conf:.1%} confident</div></div>')


# ─── GradCAM: shows which pixels made the model decide ──────────────────
def gradcam_layer(model, arch):
    if arch and "ResNet" in arch:
        return model.layer4[-1]
    return model.features[-1]                     # EfficientNet / MobileNet


def gradcam_overlay(model, arch, img, class_idx):
    store = {}

    def fwd_hook(_, __, out):
        store["act"] = out.detach()
        out.register_hook(lambda g: store.__setitem__("grad", g.detach()))

    handle = gradcam_layer(model, arch).register_forward_hook(fwd_hook)
    try:
        x = val_tf(img.convert("RGB")).unsqueeze(0).to(DEVICE).requires_grad_(True)
        model.eval()
        model.zero_grad()
        with torch.enable_grad():
            out = model(x)
            out[0, class_idx].backward()
    finally:
        handle.remove()                           # hooks never pile up

    w = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * store["act"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    base = np.array(img.convert("RGB").resize((224, 224))).astype(np.float32)
    heat = (cm.jet(cam)[:, :, :3] * 255).astype(np.float32)
    return Image.fromarray((0.55 * base + 0.45 * heat).astype(np.uint8))


# ═════════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙ SETTINGS")
    arch = st.selectbox("Model architecture (for training)",
                        ["ResNet-18", "ResNet-50", "EfficientNet-B0", "MobileNetV3-Large"])
    epochs_in = st.slider("Epochs", 1, 50, 5)
    batch_size = st.select_slider("Batch size", options=[16, 32, 64, 128], value=32)
    lr = st.select_slider("Learning rate", options=[1e-4, 3e-4, 5e-4, 1e-3, 3e-3], value=1e-3,
                          format_func=lambda x: f"{x:.0e}")
    use_sched = st.checkbox("Cosine LR scheduler", value=True)
    unfreeze_all = st.checkbox("Fine-tune all layers (slower, needs more data)", value=False)
    st.markdown("---")
    threshold = st.slider("Confidence limit for a clear answer", 0.50, 0.99, 0.60, 0.01,
                          help="Below this, the app says NOT SURE instead of guessing.")
    st.markdown("---")
    badge = ('<span class="badge b-gpu">🟢 CUDA GPU</span>' if DEVICE.type == "cuda"
             else '<span class="badge b-cpu">🔴 CPU</span>')
    st.markdown(f"**Device:** {badge}", unsafe_allow_html=True)
    if st.session_state.model_obj is not None:
        st.success(f"Model ready: {st.session_state.arch}")
    else:
        st.info("No model yet - train one or load a checkpoint.")

st.markdown("""
<div class="hud">
  <div class="hud-title">🛸 AEROVISION AI</div>
  <div class="hud-sub">BIRD vs DRONE CLASSIFIER &nbsp;|&nbsp; TRANSFER LEARNING &nbsp;|&nbsp; PyTorch</div>
</div>
""", unsafe_allow_html=True)

tab_pred, tab_batch, tab_train, tab_eval = st.tabs(
    ["🔍 Predict", "📦 Batch Predict", "🚀 Train", "📈 Analytics"])

# ═════════════════════════════════════════
#  TAB: PREDICT
# ═════════════════════════════════════════
with tab_pred:
    st.markdown("## IS IT A BIRD OR A DRONE?")
    model = st.session_state.model_obj
    if model is None:
        st.info("Go to the **Train** tab and train a model (or upload a .pth checkpoint there) first.")
    else:
        up = st.file_uploader("Upload an image (JPG / PNG)", type=["jpg", "jpeg", "png", "webp"])
        show_cam = st.checkbox("Show GradCAM heat-map (what the model looked at)", value=True)
        if up:
            img = Image.open(up).convert("RGB")
            idx, conf, probs = predict(model, img)
            c1, c2 = st.columns(2)
            with c1:
                if show_cam:
                    try:
                        st.image(gradcam_overlay(model, st.session_state.arch, img, idx),
                                 caption="GradCAM - red = most important region",
                                 use_container_width=True)
                    except Exception as e:
                        st.image(img, caption="Input image", use_container_width=True)
                        st.caption(f"GradCAM unavailable: {e}")
                else:
                    st.image(img, caption="Input image", use_container_width=True)
            with c2:
                st.markdown(verdict_html(idx, conf, threshold), unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                fig, ax = dark_fig(1, 5, 2.2)
                ax[0].barh([c.capitalize() for c in CLASSES], probs,
                           color=["#00ff88" if i == idx else "#1a3a5c" for i in range(len(CLASSES))],
                           edgecolor="#2a5a7c")
                ax[0].set_xlim(0, 1)
                ax[0].set_xlabel("Probability", color="#7fa3c2")
                for i, p in enumerate(probs):
                    ax[0].text(min(p + 0.02, 0.85), i, f"{p:.1%}", va="center", color="#c8dff0")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

# ═════════════════════════════════════════
#  TAB: BATCH PREDICT
# ═════════════════════════════════════════
with tab_batch:
    st.markdown("## BATCH PREDICTION")
    model = st.session_state.model_obj
    if model is None:
        st.info("Train a model or load a checkpoint first.")
    else:
        zf = st.file_uploader("Upload a ZIP of images", type=["zip"])
        if zf:
            rows = []
            with zipfile.ZipFile(io.BytesIO(zf.read())) as z:
                names = [n for n in z.namelist()
                         if Path(n).suffix.lower() in IMG_EXT and not n.startswith("__MACOSX")]
                prog = st.progress(0.0)
                for i, n in enumerate(names):
                    try:
                        with z.open(n) as fh:
                            img = Image.open(fh).convert("RGB")
                        idx, conf, _ = predict(model, img)
                        answer = (f"It is a {CLASSES[idx]}" if conf >= threshold
                                  else f"Not sure (maybe {CLASSES[idx]})")
                        rows.append({"File": n, "Answer": answer, "Class": CLASSES[idx],
                                     "Confidence": f"{conf:.1%}"})
                    except Exception as e:
                        rows.append({"File": n, "Answer": f"Unreadable ({e})", "Class": "-", "Confidence": "-"})
                    prog.progress((i + 1) / max(1, len(names)))
            if rows:
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True)
                st.download_button("⬇ Download CSV", df.to_csv(index=False),
                                   "bird_drone_predictions.csv", "text/csv")
                counts = df[df["Class"].isin(CLASSES)]["Class"].value_counts()
                if len(counts):
                    fig, ax = dark_fig(1, 4, 4)
                    ax[0].pie(counts.values, labels=[c.capitalize() for c in counts.index],
                              autopct="%1.1f%%", colors=["#00ff88", "#ff6b2b"][:len(counts)],
                              textprops={"color": "#050a14", "fontsize": 10})
                    ax[0].set_title("Prediction split", color="#c8dff0")
                    st.pyplot(fig)
                    plt.close(fig)
            else:
                st.warning("No images found in the ZIP.")

# ═════════════════════════════════════════
#  TAB: TRAIN
# ═════════════════════════════════════════
with tab_train:
    st.markdown("## TRAINING")
    st.markdown("### Option A - Load an existing checkpoint")
    ck = st.file_uploader("Upload .pth checkpoint", type=["pth"])
    if ck:
        try:
            m, a = load_checkpoint(io.BytesIO(ck.read()))
            st.session_state.model_obj, st.session_state.arch = m, a
            st.success(f"Loaded checkpoint ({a}). Go to the Predict tab.")
        except Exception as e:
            st.error(f"Could not load checkpoint: {e}")

    st.markdown("---")
    st.markdown("### Option B - Train from the dataset")
    try:
        train_items, val_items = get_data()
        data_ok = True
    except Exception as e:
        data_ok = False
        st.error(f"Dataset problem: {e}")
        st.caption("Folders named 'bird' and 'drone' must exist somewhere inside the dataset "
                   "(optionally under train/ and valid/). To use local files set AEROVISION_DATA_DIR.")

    if data_ok:
        tr_counts = np.bincount([y for _, y in train_items], minlength=2)
        va_counts = np.bincount([y for _, y in val_items], minlength=2)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Train images", len(train_items))
        c2.metric("Validation images", len(val_items))
        c3.metric("Birds (train)", int(tr_counts[0]))
        c4.metric("Drones (train)", int(tr_counts[1]))
        if max(tr_counts) > 2 * max(1, min(tr_counts)):
            st.warning("Classes are imbalanced - class weights are applied automatically.")

        n_checked, bad = check_samples(train_items)
        if len(bad) == n_checked:
            st.error("None of the sampled images could be loaded - training is blocked.")
            for pth, err in bad[:3]:
                st.code(f"{pth}\n{err}")
            can_train = False
        else:
            can_train = True
            if bad:
                st.warning(f"{len(bad)} of {n_checked} sampled images are unreadable (they will be skipped).")
                for pth, err in bad[:3]:
                    st.code(f"{pth}\n{err}")
            else:
                st.caption(f"Pre-flight check passed: {n_checked} sample images loaded correctly.")

        if can_train and st.button("🚀 START TRAINING"):
            train_loader, val_loader = make_loaders(train_items, val_items, batch_size)
            model = build_model(arch, unfreeze_all)
            with st.spinner("Training ..."):
                model, best = train_model(model, arch, train_loader, val_loader, train_items,
                                          epochs_in, lr, use_sched)
            st.session_state.model_obj, st.session_state.arch = model, arch
            torch.save({"model_state": model.state_dict(), "arch": arch, "classes": CLASSES},
                       CHECKPOINT_PATH)
            st.success(f"✅ Done. Best validation accuracy: **{best:.2f}%**. "
                       f"Saved to `{CHECKPOINT_PATH}`. Open the Predict tab.")
            st.balloons()

    if st.session_state.model_obj is not None:
        st.download_button("💾 Download current model (.pth)",
                           checkpoint_bytes(st.session_state.model_obj, st.session_state.arch),
                           file_name=CHECKPOINT_PATH)

# ═════════════════════════════════════════
#  TAB: ANALYTICS
# ═════════════════════════════════════════
with tab_eval:
    st.markdown("## EVALUATION")
    model = st.session_state.model_obj
    if model is None:
        st.info("Train a model or load a checkpoint first.")
    else:
        try:
            _, val_items = get_data()
            ok = True
        except Exception as e:
            ok = False
            st.warning(f"Dataset not available for evaluation: {e}")
        if ok and st.button("🔬 Run full evaluation"):
            val_loader = make_val_loader(val_items, batch_size)
            with st.spinner("Evaluating on the validation set ..."):
                cmx, rep = evaluate(model, val_loader)
            st.metric("Overall accuracy", f"{rep['accuracy'] * 100:.2f}%")
            st.markdown("### Per-class metrics")
            st.dataframe(pd.DataFrame({
                c: {"Precision": f"{rep[c]['precision']:.3f}", "Recall": f"{rep[c]['recall']:.3f}",
                    "F1-score": f"{rep[c]['f1-score']:.3f}", "Images": int(rep[c]['support'])}
                for c in CLASSES}).T, use_container_width=True)
            st.caption("Recall for **drone** = share of real drones that were caught. "
                       "Missing a drone is usually the costly mistake.")
            st.markdown("### Confusion matrix")
            fig, ax = plt.subplots(figsize=(5, 4), facecolor="#050a14")
            sns.heatmap(cmx, annot=True, fmt="d", cmap="YlOrRd", ax=ax,
                        xticklabels=CLASSES, yticklabels=CLASSES, linewidths=.5,
                        annot_kws={"size": 12, "color": "#050a14"})
            ax.set_xlabel("Predicted", color="#c8dff0")
            ax.set_ylabel("True", color="#c8dff0")
            ax.tick_params(colors="#c8dff0")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        if os.path.exists(HISTORY_PATH):
            with open(HISTORY_PATH) as f:
                h = json.load(f)
            if h.get("train_loss"):
                st.markdown("### Last training run")
                fig, ax = dark_fig(2, 10, 3)
                e = range(1, len(h["train_loss"]) + 1)
                ax[0].plot(e, h["train_loss"], color="#ff6b2b", lw=2, label="Train")
                ax[0].plot(e, h["val_loss"], color="#00d4ff", lw=2, label="Val")
                ax[0].set_title("Loss", color="#c8dff0")
                ax[0].legend(framealpha=0, labelcolor="#c8dff0", fontsize=8)
                ax[1].plot(e, h["val_acc"], color="#00ff88", lw=2)
                ax[1].set_title("Validation accuracy (%)", color="#c8dff0")
                ax[1].set_ylim(0, 100)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

st.markdown("---")
st.caption("AeroVision AI - Bird vs Drone | PyTorch | Transfer Learning | GradCAM")
