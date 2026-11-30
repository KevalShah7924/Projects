#  Project: Aerial Object Classification & Detection (Advanced)


import os
import io
import zipfile
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import streamlit as st
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import torchvision.transforms as transforms
from torchvision import datasets, models
from sklearn.metrics import confusion_matrix, classification_report
from huggingface_hub import snapshot_download


# ─────────────────────────────────────────
#  PAGE CONFIG  (must be first st call)
# ─────────────────────────────────────────
st.set_page_config(
    page_title="AeroVision AI",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
#  CUSTOM CSS  — aviation dark theme
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&family=Inter:wght@300;400;500&display=swap');

:root {
    --bg:        #050a14;
    --panel:     #0b1628;
    --border:    #1a3a5c;
    --accent:    #00d4ff;
    --accent2:   #ff6b2b;
    --success:   #00ff88;
    --danger:    #ff3b5c;
    --text:      #c8dff0;
    --muted:     #4a7090;
}

html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--panel) !important;
    border-right: 1px solid var(--border);
}

/* Headings */
h1, h2, h3 { font-family: 'Orbitron', monospace !important; letter-spacing: 0.05em; }
h1 { color: var(--accent) !important; font-size: 1.8rem !important; }
h2 { color: var(--text)   !important; font-size: 1.2rem !important; }
h3 { color: var(--accent2)!important; font-size: 1rem  !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #003d66, #005a8f) !important;
    color: var(--accent) !important;
    border: 1px solid var(--accent) !important;
    border-radius: 4px !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.08em !important;
    padding: 0.5rem 1.2rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #005a8f, #0080c8) !important;
    box-shadow: 0 0 12px var(--accent) !important;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    padding: 0.8rem !important;
}

/* Inputs */
.stNumberInput input, .stTextInput input, .stSelectbox select {
    background: #0a1929 !important;
    color: var(--accent) !important;
    border-color: var(--border) !important;
    font-family: 'Share Tech Mono', monospace !important;
}

/* Progress bar */
.stProgress > div > div { background-color: var(--accent) !important; }

/* Info / success / error boxes */
.stAlert { border-radius: 4px !important; border-left: 3px solid var(--accent) !important; }

/* Divider */
hr { border-color: var(--border) !important; }

/* Tab styling */
.stTabs [data-baseweb="tab"] { font-family: 'Orbitron', monospace !important; font-size: 0.7rem !important; }
.stTabs [aria-selected="true"] { color: var(--accent) !important; border-bottom-color: var(--accent) !important; }

/* Code / mono */
code { font-family: 'Share Tech Mono', monospace !important; color: var(--accent2) !important; }

/* HUD header bar */
.hud-header {
    background: linear-gradient(90deg, #001f3d, #003366);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 1rem 1.5rem;
    margin-bottom: 1.5rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.hud-title {
    font-family: 'Orbitron', monospace;
    font-size: 1.4rem;
    color: var(--accent);
    letter-spacing: 0.12em;
}
.hud-sub {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: var(--muted);
    margin-top: 0.3rem;
}
.badge {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    padding: 3px 10px;
    border-radius: 20px;
    border: 1px solid;
}
.badge-gpu  { color: var(--success); border-color: var(--success); background: rgba(0,255,136,0.08); }
.badge-cpu  { color: var(--danger);  border-color: var(--danger);  background: rgba(255,59,92,0.08); }
.badge-amp  { color: var(--accent);  border-color: var(--accent);  background: rgba(0,212,255,0.08); }
.pred-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.2rem;
    text-align: center;
}
.pred-label { font-family: 'Orbitron', monospace; font-size: 1.5rem; color: var(--accent2); }
.pred-conf  { font-family: 'Share Tech Mono', monospace; font-size: 1.1rem; color: var(--success); }
</style>
""", unsafe_allow_html=True)


#  CONFIGURATION

# ─────────────────────────────────────────
# DATASET CONFIGURATION — HUGGING FACE
# ─────────────────────────────────────────

from pathlib import Path
from huggingface_hub import snapshot_download

HF_REPO_ID = "Monkey-1-Luffy/bigdata"


@st.cache_resource
def get_dataset_directory():

    # Download the Hugging Face dataset
    repo_path = Path(
        snapshot_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset"
        )
    )

    st.write("Hugging Face snapshot path:", str(repo_path))

    # Display the actual downloaded folder structure
    st.write("Dataset folders found:")

    for folder, dirs, files in os.walk(repo_path):
        relative_path = Path(folder).relative_to(repo_path)

        st.write({
            "folder": str(relative_path),
            "subfolders": dirs,
            "files": files[:10]
        })

    # Search for training and validation folders
    for folder, dirs, files in os.walk(repo_path):

        folder_names = {
            name.lower(): name for name in dirs
        }

        train_name = (
            folder_names.get("train")
            or folder_names.get("training")
        )

        valid_name = (
            folder_names.get("valid")
            or folder_names.get("validation")
            or folder_names.get("val")
        )

        if train_name and valid_name:

            dataset_path = Path(folder)

            train_path = dataset_path / train_name
            valid_path = dataset_path / valid_name

            # Check that both folders contain class folders
            if (
                train_path.is_dir()
                and valid_path.is_dir()
                and any(p.is_dir() for p in train_path.iterdir())
                and any(p.is_dir() for p in valid_path.iterdir())
            ):
                st.success(
                    f"Dataset found successfully: {dataset_path}"
                )

                return str(dataset_path)

    raise FileNotFoundError(
        "Could not find training and validation folders "
        f"in Hugging Face dataset: {repo_path}"
    )



DEFAULT_DATA_DIR = get_dataset_directory()

ALL_CLASSES      = ['bird', 'drone', 'airplane', 'helicopter']
CHECKPOINT_PATH  = "aerovision_checkpoint.pth"
HISTORY_PATH     = "aerovision_history.json"

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP  = DEVICE.type == "cuda"          # Mixed precision only on GPU
SCALER   = GradScaler() if USE_AMP else None

#  TRANSFORMS
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# 
#  SESSION STATE DEFAULTS
# 
for key, val in {
    "train_loss_history": [],
    "val_loss_history":   [],
    "val_acc_history":    [],
    "classes":            ['bird', 'drone'],
    "trained":            False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = val



#  SIDEBAR — CONFIGURATION
with st.sidebar:
    st.markdown('<div class="hud-title" style="font-size:1rem;">⚙ CONFIG</div>', unsafe_allow_html=True)
    st.markdown("---")

    data_dir = DEFAULT_DATA_DIR
    st.sidebar.success("Hugging Face dataset path configured")

    # Auto-detect classes from dataset if available
    def detect_classes(data_dir):
        train_path = os.path.join(data_dir, 'train')
        if os.path.exists(train_path):
            return sorted([d for d in os.listdir(train_path)
                           if os.path.isdir(os.path.join(train_path, d))])
        return ['bird', 'drone']

    detected = detect_classes(data_dir)
    st.markdown(f"**Detected classes:** `{', '.join(detected)}`")
    st.session_state.classes = detected

    st.markdown("---")
    arch = st.selectbox("Model Architecture", [
        "ResNet-18", "ResNet-50", "EfficientNet-B0", "MobileNetV3-Large"
    ])

    epochs_input = st.slider("Epochs", 1, 50, 5)
    batch_size   = st.select_slider("Batch Size", options=[16, 32, 64, 128], value=64)
    lr           = st.select_slider("Learning Rate",
                                    options=[1e-4, 3e-4, 5e-4, 1e-3, 3e-3],
                                    value=1e-3,
                                    format_func=lambda x: f"{x:.0e}")
    use_scheduler = st.checkbox("CosineAnnealingLR Scheduler", value=True)
    unfreeze_all  = st.checkbox("Unfreeze All Layers (full fine-tune)", value=False)

    st.markdown("---")
    device_badge = (
        '<span class="badge badge-gpu">🟢 CUDA GPU</span>' if DEVICE.type == "cuda"
        else '<span class="badge badge-cpu">🔴 CPU</span>'
    )
    amp_badge = '<span class="badge badge-amp">⚡ AMP ON</span>' if USE_AMP else ""
    st.markdown(f"**Device:** {device_badge} {amp_badge}", unsafe_allow_html=True)
    if DEVICE.type == "cuda":
        st.markdown(f"`{torch.cuda.get_device_name(0)}`")
        mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        st.markdown(f"VRAM: `{mem:.1f} GB`")

    st.markdown("---")
    st.markdown('<div style="font-family:\'Share Tech Mono\',monospace;font-size:0.65rem;color:#4a7090;">AeroVision AI v2.0<br>© 2025 Aerial Intelligence Lab</div>', unsafe_allow_html=True)


#  HUD HEADER
st.markdown("""
<div class="hud-header">
    <div>
        <div class="hud-title">🛸 AEROVISION AI</div>
        <div class="hud-sub">AERIAL OBJECT CLASSIFICATION & DETECTION SYSTEM — ADVANCED MODULE</div>
    </div>
    <div style="text-align:right; font-family:'Share Tech Mono',monospace; font-size:0.65rem; color:#4a7090;">
        STATUS: ONLINE<br>MODE: CLASSIFICATION<br>ENGINE: PyTorch
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  DATASET LOADING
# ─────────────────────────────────────────
@st.cache_data(ttl=600, show_spinner=False)
def load_datasets(data_dir):
    train_path = os.path.join(data_dir, 'train')
    valid_path = os.path.join(data_dir, 'valid')
    if not os.path.exists(train_path):
        return None, None
    try:
        train_ds = datasets.ImageFolder(train_path, transform=train_transform)
        valid_ds = datasets.ImageFolder(valid_path, transform=val_transform)
        return train_ds, valid_ds
    except Exception as e:
        st.error(f"Dataset error: {e}")
        return None, None

train_dataset, valid_dataset = load_datasets(data_dir)
CLASSES = st.session_state.classes

if train_dataset:
    CLASSES = train_dataset.classes
    st.session_state.classes = CLASSES
    pin = DEVICE.type == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=pin, persistent_workers=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=pin, persistent_workers=True)


#  MODEL BUILDER

def build_model(arch_name, num_classes, unfreeze_all=False):
    if arch_name == "ResNet-18":
        model = models.resnet18(pretrained=True)
        if not unfreeze_all:
            for p in model.parameters(): p.requires_grad = False
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.fc.in_features, num_classes)
        )
    elif arch_name == "ResNet-50":
        model = models.resnet50(pretrained=True)
        if not unfreeze_all:
            for p in model.parameters(): p.requires_grad = False
        model.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(model.fc.in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    elif arch_name == "EfficientNet-B0":
        model = models.efficientnet_b0(pretrained=True)
        if not unfreeze_all:
            for p in model.parameters(): p.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes)
        )
    elif arch_name == "MobileNetV3-Large":
        model = models.mobilenet_v3_large(pretrained=True)
        if not unfreeze_all:
            for p in model.parameters(): p.requires_grad = False
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch: {arch_name}")
    return model.to(DEVICE)


@st.cache_resource(show_spinner=False)
def get_model(arch_name, num_classes, unfreeze_all):
    return build_model(arch_name, num_classes, unfreeze_all)


#  GRAD-CAM
class GradCAM:
    def __init__(self, model, target_layer):
        self.model       = model
        self.gradients   = None
        self.activations = None
        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_backward_hook(self._save_gradients)

    def _save_activations(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradients(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        self.model.zero_grad()
        output[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def get_gradcam_layer(model, arch_name):
    if "ResNet" in arch_name:
        return model.layer4[-1]
    elif "EfficientNet" in arch_name:
        return model.features[-1]
    elif "MobileNet" in arch_name:
        return model.features[-1]
    return None


def overlay_gradcam(image_pil, cam):
    heatmap = cm.jet(cam)[:, :, :3]
    heatmap = (heatmap * 255).astype(np.uint8)
    heatmap_img = Image.fromarray(heatmap).resize(image_pil.size, Image.BILINEAR)
    base = np.array(image_pil.convert("RGB")).astype(np.float32)
    overlay = 0.55 * base + 0.45 * np.array(heatmap_img).astype(np.float32)
    return Image.fromarray(overlay.astype(np.uint8))


#  TRAINING
def train_model(model, epochs, lr, use_scheduler):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if use_scheduler else None

    st.session_state.train_loss_history = []
    st.session_state.val_loss_history   = []
    st.session_state.val_acc_history    = []

    progress_bar = st.progress(0)
    status_text  = st.empty()
    chart_holder = st.empty()

    total_batches = len(train_loader) * epochs

    for epoch in range(epochs):
        # ── Train ──────────────────────────────
        model.train()
        running_loss = 0.0
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if USE_AMP:
                with autocast():
                    outputs = model(inputs)
                    loss    = criterion(outputs, labels)
                SCALER.scale(loss).backward()
                SCALER.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                SCALER.step(optimizer)
                SCALER.update()
            else:
                outputs = model(inputs)
                loss    = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            running_loss += loss.item()
            current_batch = epoch * len(train_loader) + batch_idx + 1
            progress_bar.progress(current_batch / total_batches)

        avg_train_loss = running_loss / len(train_loader)

        # ── Validate ───────────────────────────
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in valid_loader:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)
                if USE_AMP:
                    with autocast():
                        outputs = model(inputs)
                        val_loss += criterion(outputs, labels).item()
                else:
                    outputs   = model(inputs)
                    val_loss += criterion(outputs, labels).item()
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total   += labels.size(0)

        avg_val_loss = val_loss / len(valid_loader)
        val_acc      = correct / total if total > 0 else 0.0

        st.session_state.train_loss_history.append(avg_train_loss)
        st.session_state.val_loss_history.append(avg_val_loss)
        st.session_state.val_acc_history.append(val_acc * 100)

        if scheduler:
            scheduler.step()

        status_text.markdown(
            f"**Epoch {epoch+1}/{epochs}** | "
            f"Train Loss: `{avg_train_loss:.4f}` | "
            f"Val Loss: `{avg_val_loss:.4f}` | "
            f"Val Acc: `{val_acc*100:.2f}%` | "
            f"LR: `{optimizer.param_groups[0]['lr']:.2e}`"
        )

        # Live chart
        fig, axes = plt.subplots(1, 2, figsize=(10, 3),
                                 facecolor='#050a14')
        for ax in axes:
            ax.set_facecolor('#0b1628')
            ax.tick_params(colors='#4a7090')
            ax.spines['bottom'].set_color('#1a3a5c')
            ax.spines['left'].set_color('#1a3a5c')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        ep_range = range(1, epoch + 2)
        axes[0].plot(ep_range, st.session_state.train_loss_history, color='#ff6b2b', lw=2, label='Train Loss')
        axes[0].plot(ep_range, st.session_state.val_loss_history,   color='#00d4ff', lw=2, label='Val Loss')
        axes[0].set_title("Loss", color='#c8dff0', fontsize=10)
        axes[0].legend(framealpha=0, labelcolor='#c8dff0', fontsize=8)

        axes[1].plot(ep_range, st.session_state.val_acc_history, color='#00ff88', lw=2)
        axes[1].set_title("Validation Accuracy (%)", color='#c8dff0', fontsize=10)
        axes[1].set_ylim(0, 100)

        plt.tight_layout()
        chart_holder.pyplot(fig)
        plt.close(fig)

    progress_bar.progress(1.0)
    st.success(f"✅ Training complete! Final Val Accuracy: **{st.session_state.val_acc_history[-1]:.2f}%**")
    st.balloons()
    st.session_state.trained = True

    # Save history
    with open(HISTORY_PATH, 'w') as f:
        json.dump({
            "train_loss": st.session_state.train_loss_history,
            "val_loss":   st.session_state.val_loss_history,
            "val_acc":    st.session_state.val_acc_history,
        }, f)
    return model


# ─────────────────────────────────────────
#  EVALUATE — confusion matrix + report
# ─────────────────────────────────────────
def full_evaluate(model, loader, class_names):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(DEVICE)
            if USE_AMP:
                with autocast():
                    outputs = model(inputs)
            else:
                outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm_arr = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds,
                                   target_names=class_names, output_dict=True)
    return cm_arr, report


# ─────────────────────────────────────────
#  PREDICTION HELPER
# ─────────────────────────────────────────
def predict_image(model, image_pil, class_names):
    tensor = val_transform(image_pil.convert("RGB")).unsqueeze(0).to(DEVICE)
    model.eval()
    with torch.no_grad():
        if USE_AMP:
            with autocast():
                outputs = model(tensor)
        else:
            outputs = model(tensor)
        probs = F.softmax(outputs[0], dim=0)
        conf, pred_idx = torch.max(probs, 0)
    return class_names[pred_idx.item()], conf.item(), probs.cpu().numpy()


# ─────────────────────────────────────────
#  MAIN TABS
# ─────────────────────────────────────────
tabs = st.tabs(["📊 Dashboard", "🚀 Train", "🔍 Predict", "📦 Batch Predict", "📈 Analytics"])

# ══════════════════════════════════════════
#  TAB 0 — DASHBOARD
# ══════════════════════════════════════════
with tabs[0]:
    st.markdown("## SYSTEM DASHBOARD")
    if train_dataset:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Training Samples",   len(train_dataset))
        c2.metric("Validation Samples", len(valid_dataset))
        c3.metric("Classes",            len(CLASSES))
        c4.metric("Architecture",       arch)

        st.markdown("### Class Distribution")
        train_counts = {cls: 0 for cls in CLASSES}
        for _, label in train_dataset.samples:
            train_counts[train_dataset.classes[label]] += 1

        fig, ax = plt.subplots(figsize=(8, 3), facecolor='#050a14')
        ax.set_facecolor('#0b1628')
        colors = ['#00d4ff', '#ff6b2b', '#00ff88', '#ff3b5c']
        bars = ax.bar(list(train_counts.keys()), list(train_counts.values()),
                      color=colors[:len(CLASSES)], edgecolor='#1a3a5c', linewidth=0.8)
        ax.set_title("Training Samples per Class", color='#c8dff0', fontsize=11)
        ax.tick_params(colors='#4a7090')
        for spine in ax.spines.values(): spine.set_color('#1a3a5c')
        for bar, val in zip(bars, train_counts.values()):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    str(val), ha='center', color='#c8dff0', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.warning(f"⚠ Dataset not found at: `{data_dir}`")
        st.info("Expected structure:\n```\ndataset/\n  images/\n    train/\n      bird/ drone/ ...\n    valid/\n      bird/ drone/ ...\n```")


# ══════════════════════════════════════════
#  TAB 1 — TRAIN
# ══════════════════════════════════════════
with tabs[1]:
    st.markdown("## TRAINING MODULE")
    if not train_dataset:
        st.error("Dataset not loaded. Check your Dataset Directory in the sidebar.")
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🚀 START TRAINING"):
                model = get_model(arch, len(CLASSES), unfreeze_all)
                # clear cache so we don't reuse old model
                get_model.clear()
                model = build_model(arch, len(CLASSES), unfreeze_all)
                with st.spinner("Initializing training pipeline..."):
                    model = train_model(model, epochs_input, lr, use_scheduler)
                st.session_state["model_obj"] = model

        with col_b:
            if st.button("💾 SAVE CHECKPOINT"):
                if "model_obj" in st.session_state:
                    torch.save({
                        "model_state": st.session_state.model_obj.state_dict(),
                        "arch":        arch,
                        "classes":     CLASSES,
                    }, CHECKPOINT_PATH)
                    st.success(f"Checkpoint saved → `{CHECKPOINT_PATH}`")
                else:
                    st.warning("Train a model first.")

        st.markdown("---")
        st.markdown("### Load Checkpoint")
        ckpt_file = st.file_uploader("Upload .pth checkpoint", type=["pth"])
        if ckpt_file:
            ckpt = torch.load(io.BytesIO(ckpt_file.read()), map_location=DEVICE)
            loaded_arch    = ckpt.get("arch", arch)
            loaded_classes = ckpt.get("classes", CLASSES)
            loaded_model   = build_model(loaded_arch, len(loaded_classes), False)
            loaded_model.load_state_dict(ckpt["model_state"])
            loaded_model.eval()
            st.session_state["model_obj"] = loaded_model
            st.session_state["classes"]   = loaded_classes
            st.success(f"✅ Loaded checkpoint — arch: `{loaded_arch}`, classes: `{loaded_classes}`")

        # Show previous training history if exists
        if os.path.exists(HISTORY_PATH):
            with open(HISTORY_PATH) as f:
                hist = json.load(f)
            if hist["train_loss"]:
                st.markdown("### Previous Training History")
                fig, axes = plt.subplots(1, 2, figsize=(10, 3), facecolor='#050a14')
                for ax in axes:
                    ax.set_facecolor('#0b1628')
                    ax.tick_params(colors='#4a7090')
                    for sp in ax.spines.values(): sp.set_color('#1a3a5c')
                ep = range(1, len(hist["train_loss"]) + 1)
                axes[0].plot(ep, hist["train_loss"], color='#ff6b2b', lw=2, label='Train')
                axes[0].plot(ep, hist["val_loss"],   color='#00d4ff', lw=2, label='Val')
                axes[0].set_title("Loss Curves", color='#c8dff0')
                axes[0].legend(framealpha=0, labelcolor='#c8dff0', fontsize=8)
                axes[1].plot(ep, hist["val_acc"], color='#00ff88', lw=2)
                axes[1].set_title("Val Accuracy (%)", color='#c8dff0')
                axes[1].set_ylim(0, 100)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)


# ══════════════════════════════════════════
#  TAB 2 — PREDICT
# ══════════════════════════════════════════
with tabs[2]:
    st.markdown("## PREDICTION MODULE")
    active_model = st.session_state.get("model_obj", None)
    if active_model is None:
        st.info("Train a model or load a checkpoint first.")
    else:
        uploaded = st.file_uploader("Upload aerial image (JPG / PNG)", type=["jpg","jpeg","png"])
        show_gradcam = st.checkbox("Show GradCAM Heatmap", value=True)

        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            label, confidence, probs = predict_image(active_model, image, st.session_state.classes)

            col1, col2 = st.columns([1, 1])
            with col1:
                if show_gradcam:
                    grad_layer = get_gradcam_layer(active_model, arch)
                    if grad_layer is not None:
                        gradcam = GradCAM(active_model, grad_layer)
                        tensor  = val_transform(image).unsqueeze(0).to(DEVICE).requires_grad_(True)
                        cam_map = gradcam.generate(tensor)
                        overlay = overlay_gradcam(image.resize((224,224)), cam_map)
                        st.image(overlay, caption="GradCAM Heatmap", use_column_width=True)
                    else:
                        st.image(image, caption="Input Image", use_column_width=True)
                else:
                    st.image(image, caption="Input Image", use_column_width=True)

            with col2:
                st.markdown(f"""
                <div class="pred-card">
                    <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#4a7090;margin-bottom:0.5rem;">CLASSIFICATION RESULT</div>
                    <div class="pred-label">{label.upper()}</div>
                    <div class="pred-conf">{confidence:.2%} confidence</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**Class Probabilities**")
                prob_df = pd.DataFrame({
                    "Class": st.session_state.classes,
                    "Probability": [f"{p:.4f}" for p in probs],
                    "Confidence %": [f"{p*100:.2f}%" for p in probs],
                }).set_index("Class")
                st.dataframe(prob_df, use_container_width=True)

                fig, ax = plt.subplots(figsize=(5, 2.5), facecolor='#050a14')
                ax.set_facecolor('#0b1628')
                colors = ['#00d4ff' if c == label else '#1a3a5c'
                          for c in st.session_state.classes]
                ax.barh(st.session_state.classes, probs, color=colors, edgecolor='#2a5a7c')
                ax.set_xlim(0, 1)
                ax.tick_params(colors='#4a7090', labelsize=8)
                for sp in ax.spines.values(): sp.set_color('#1a3a5c')
                ax.set_xlabel("Probability", color='#4a7090', fontsize=8)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)


# ══════════════════════════════════════════
#  TAB 3 — BATCH PREDICT
# ══════════════════════════════════════════
with tabs[3]:
    st.markdown("## BATCH PREDICTION")
    active_model = st.session_state.get("model_obj", None)
    if active_model is None:
        st.info("Train a model or load a checkpoint first.")
    else:
        zip_file = st.file_uploader("Upload ZIP of images", type=["zip"])
        if zip_file:
            results = []
            with zipfile.ZipFile(io.BytesIO(zip_file.read())) as z:
                image_names = [n for n in z.namelist()
                               if n.lower().endswith(('.jpg','.jpeg','.png'))]
                prog = st.progress(0)
                for i, name in enumerate(image_names):
                    with z.open(name) as img_file:
                        img = Image.open(img_file).convert("RGB")
                        label, conf, _ = predict_image(active_model, img, st.session_state.classes)
                        results.append({"File": name, "Prediction": label, "Confidence": f"{conf:.2%}"})
                    prog.progress((i + 1) / len(image_names))

            df = pd.DataFrame(results)
            st.dataframe(df, use_container_width=True)

            csv = df.to_csv(index=False)
            st.download_button("⬇ Download CSV", csv, "batch_predictions.csv", "text/csv")

            # Summary pie chart
            pred_counts = df["Prediction"].value_counts()
            fig, ax = plt.subplots(figsize=(4, 4), facecolor='#050a14')
            ax.set_facecolor('#050a14')
            colors = ['#00d4ff', '#ff6b2b', '#00ff88', '#ff3b5c']
            wedges, texts, autotexts = ax.pie(
                pred_counts.values, labels=pred_counts.index,
                autopct='%1.1f%%', colors=colors[:len(pred_counts)],
                textprops={'color': '#c8dff0', 'fontsize': 9}
            )
            for at in autotexts: at.set_color('#050a14')
            ax.set_title("Prediction Distribution", color='#c8dff0', pad=10)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


# ══════════════════════════════════════════
#  TAB 4 — ANALYTICS
# ══════════════════════════════════════════
with tabs[4]:
    st.markdown("## EVALUATION ANALYTICS")
    active_model = st.session_state.get("model_obj", None)
    if active_model is None:
        st.info("Train a model or load a checkpoint first.")
    elif not train_dataset:
        st.warning("Dataset not available for evaluation.")
    else:
        if st.button("🔬 Run Full Evaluation"):
            with st.spinner("Evaluating on validation set..."):
                cm_arr, report = full_evaluate(active_model, valid_loader, CLASSES)

            # Overall accuracy
            acc = report["accuracy"]
            st.metric("Overall Accuracy", f"{acc*100:.2f}%")

            # Per-class metrics
            st.markdown("### Per-Class Metrics")
            per_class = {cls: {
                "Precision": f"{report[cls]['precision']:.3f}",
                "Recall":    f"{report[cls]['recall']:.3f}",
                "F1-Score":  f"{report[cls]['f1-score']:.3f}",
                "Support":   int(report[cls]['support']),
            } for cls in CLASSES if cls in report}
            st.dataframe(pd.DataFrame(per_class).T, use_container_width=True)

            # Confusion matrix
            st.markdown("### Confusion Matrix")
            fig, ax = plt.subplots(figsize=(6, 5), facecolor='#050a14')
            ax.set_facecolor('#0b1628')
            sns.heatmap(cm_arr, annot=True, fmt='d', cmap='YlOrRd',
                        xticklabels=CLASSES, yticklabels=CLASSES,
                        ax=ax, linewidths=0.5, linecolor='#1a3a5c',
                        annot_kws={"size": 11, "color": "#050a14"})
            ax.set_xlabel("Predicted", color='#c8dff0', fontsize=10)
            ax.set_ylabel("True",      color='#c8dff0', fontsize=10)
            ax.tick_params(colors='#c8dff0')
            ax.set_title("Confusion Matrix", color='#c8dff0', fontsize=12)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


# ─────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center;font-family:\'Share Tech Mono\',monospace;'
    'font-size:0.65rem;color:#1a3a5c;">'
    'AeroVision AI v2.0 · PyTorch · GPU-Optimized · Mixed Precision · GradCAM'
    '</div>',
    unsafe_allow_html=True
)
