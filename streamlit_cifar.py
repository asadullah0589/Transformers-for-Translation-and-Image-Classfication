import os
import random
import time
from contextlib import contextmanager
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from PIL import Image

# -------------------------
# Streamlit page config
# -------------------------
st.set_page_config(page_title="CIFAR-10 Model Deployment", layout="wide")

def render_top_nav(current_page: str):
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"] {display: none !important;}
        button[kind="header"] {display: none !important;}
        [data-testid="collapsedControl"] {display: none !important;}

        /* Clear Streamlit's top header so the bar is not cut off */
        .block-container {
            padding-top: 4.5rem !important;
            padding-bottom: 1.2rem !important;
        }

        /* ── Gradient bar = the nav row itself (buttons sit INSIDE it, centred) ── */
        .block-container div[data-testid="stHorizontalBlock"]:has(div[data-testid="stButton"]) {
            background: linear-gradient(90deg, #1d4ed8 0%, #2563eb 50%, #dc2626 100%);
            border-radius: 12px;
            min-height: 140px;
            padding: 1.5rem 1rem;
            align-items: center !important;
            margin-bottom: 1rem;
        }

        /* ── Nav buttons (only the ones inside the bar) ── */
        .block-container div[data-testid="stHorizontalBlock"]:has(div[data-testid="stButton"]) button {
            border-radius: 10px;
            padding: 0.6rem 1.4rem;
            font-weight: 700;
            font-size: 1.1rem;
            letter-spacing: 0.01em;
            transition: all 0.15s ease;
            white-space: nowrap;
        }

        /* INACTIVE tab: subtle on the bar */
        .block-container div[data-testid="stHorizontalBlock"]:has(div[data-testid="stButton"]) button[kind="secondary"] {
            background: rgba(255,255,255,0.18) !important;
            border: 1.5px solid rgba(255,255,255,0.45) !important;
            color: #ffffff !important;
            box-shadow: none;
        }
        .block-container div[data-testid="stHorizontalBlock"]:has(div[data-testid="stButton"]) button[kind="secondary"]:hover {
            background: rgba(255,255,255,0.32) !important;
        }

        /* ACTIVE tab: bright white pill, clearly selected */
        .block-container div[data-testid="stHorizontalBlock"]:has(div[data-testid="stButton"]) button[kind="primary"] {
            background: #ffffff !important;
            border: 2.5px solid #ffffff !important;
            color: #1d3a8a !important;
            box-shadow: 0 4px 18px rgba(0,0,0,0.28);
            font-weight: 800;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    # Centre the two buttons together using narrow columns
    _, c_left, c_right, _ = st.columns([2.4, 1.1, 1.1, 2.4])
    with c_left:
        if st.button(
            "🌐 Translation",
            type="primary" if current_page == "translation" else "secondary",
            use_container_width=True,
        ):
            st.session_state.page = "translation"
            st.rerun()
    with c_right:
        if st.button(
            "🖼️ Classification",
            type="primary" if current_page == "classification" else "secondary",
            use_container_width=True,
        ):
            st.session_state.page = "classification"
            st.rerun()

    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

render_top_nav("classification")
st.title("CIFAR-10 Deployment: ViT vs HybridCNNMLP vs ResNetTL")

# -------------------------
# Constants
# -------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "./data_cifar10"
OUT_DIR = "./q2_outputs"

VIT_WEIGHTS = os.path.join(OUT_DIR, "vit", "vit_best.pt")
HYBRID_WEIGHTS = os.path.join(OUT_DIR, "hybrid_cnn_mlp", "hybridcnnmlp_best.pt")
RESNET_WEIGHTS = os.path.join(OUT_DIR, "resnet_transfer", "resnettl_best.pt")

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
NUM_CLASSES = 10
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

# -------------------------
# Model definitions
# -------------------------
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=256):
        super().__init__()
        assert img_size % patch_size == 0
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x

class TransformerEncoderBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x

class VisionTransformer(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10,
                 embed_dim=256, depth=6, num_heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.Sequential(*[
            TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        b = x.shape[0]
        x = self.patch_embed(x)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        x = self.blocks(x)
        x = self.norm(x)
        return self.head(x[:, 0])

class PatchCNNMLP(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10,
                 patch_feat_dim=128, hidden_dim=256):
        super().__init__()
        assert img_size % patch_size == 0
        self.patch_size = patch_size
        self.unfold = nn.Unfold(kernel_size=patch_size, stride=patch_size)

        self.patch_cnn = nn.Sequential(
            nn.Conv2d(in_chans, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.patch_proj = nn.Linear(64, patch_feat_dim)
        self.classifier = nn.Sequential(
            nn.Linear(patch_feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        b, c, h, w = x.shape
        p = self.patch_size
        patches = self.unfold(x)  # [B, C*P*P, N]
        n = patches.shape[-1]
        patches = patches.transpose(1, 2).contiguous().view(b * n, c, p, p)
        feat = self.patch_cnn(patches).flatten(1)
        feat = self.patch_proj(feat).view(b, n, -1).mean(dim=1)
        return self.classifier(feat)

# -------------------------
# Helpers
# -------------------------
def denormalize(img_tensor):
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    return torch.clamp(img_tensor.cpu() * std + mean, 0, 1)

@st.cache_resource
def load_models():
    models_dict = {}

    # ViT
    vit = VisionTransformer(
        img_size=32, patch_size=4, in_chans=3, num_classes=10,
        embed_dim=256, depth=6, num_heads=8, mlp_ratio=4.0, dropout=0.1
    )
    vit.load_state_dict(torch.load(VIT_WEIGHTS, map_location=DEVICE))
    vit.to(DEVICE).eval()
    models_dict["ViT"] = vit

    # Hybrid
    hybrid = PatchCNNMLP(
        img_size=32, patch_size=4, in_chans=3, num_classes=10,
        patch_feat_dim=128, hidden_dim=256
    )
    hybrid.load_state_dict(torch.load(HYBRID_WEIGHTS, map_location=DEVICE))
    hybrid.to(DEVICE).eval()
    models_dict["HybridCNNMLP"] = hybrid

    # ResNet transfer
    resnet = models.resnet18(weights=None)
    for p in resnet.parameters():
        p.requires_grad = False
    in_features = resnet.fc.in_features
    resnet.fc = nn.Sequential(
        nn.Linear(in_features, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES)
    )
    resnet.load_state_dict(torch.load(RESNET_WEIGHTS, map_location=DEVICE))
    resnet.to(DEVICE).eval()
    models_dict["ResNetTL"] = resnet

    return models_dict

@st.cache_resource
def load_test_dataset():
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    ])
    return datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=tfm)

def predict_one(model, img_tensor):
    with torch.no_grad():
        logits = model(img_tensor.unsqueeze(0).to(DEVICE))
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        return pred_idx, probs[pred_idx], probs

def evaluate_subset(model, dataset, n_samples=500):
    idxs = random.sample(range(len(dataset)), min(n_samples, len(dataset)))
    correct, wrong = [], []
    t0 = time.perf_counter()
    for idx in idxs:
        x, y = dataset[idx]
        pred, conf, _ = predict_one(model, x)
        row = {"idx": idx, "true": y, "pred": pred, "conf": conf}
        if pred == y:
            correct.append(row)
        else:
            wrong.append(row)
    elapsed = time.perf_counter() - t0
    acc = 100.0 * len(correct) / len(idxs)
    return acc, elapsed, correct, wrong

def render_prediction_grid(rows, dataset, title, class_names, images_per_row=4, max_items=12):
    st.markdown(f"### {title}")
    if len(rows) == 0:
        st.info("No samples to show.")
        return

    rows = rows[:max_items]
    for start in range(0, len(rows), images_per_row):
        chunk = rows[start:start + images_per_row]
        cols = st.columns(images_per_row)
        for col, row in zip(cols, chunk):
            x, y = dataset[row["idx"]]
            pred_name = class_names[row["pred"]]
            true_name = class_names[y]
            conf_pct = row["conf"] * 100.0
            status = "✅ Correct" if row["pred"] == y else "❌ Incorrect"
            with col:
                st.image(
                    denormalize(x).permute(1, 2, 0).numpy(),
                    use_column_width=True
                )
                st.markdown(
                    f"<div style='color:#000000; font-size:1.05rem; line-height:1.5; margin-top:0.2rem;'>"
                    f"<b>{status}</b><br>"
                    f"Idx: {row['idx']}<br>"
                    f"True: {true_name}<br>"
                    f"Pred: {pred_name}<br>"
                    f"Conf: {conf_pct:.1f}%</div>",
                    unsafe_allow_html=True,
                )

@contextmanager
def busy_indicator(message):
    """Big spinning circle + 'please wait' note while the model(s) run."""
    box = st.empty()

    def show(msg):
        box.markdown(
            "<style>@keyframes busy-spin { to { transform: rotate(360deg); } }</style>"
            "<div style='display:flex; align-items:center; gap:1.3rem; padding:1.2rem 1.6rem; "
            "background:#eff6ff; border:1.5px solid #bfdbfe; border-radius:14px; margin:0.6rem 0;'>"
            "<div style='width:56px; height:56px; flex:none; border:6px solid #bfdbfe; "
            "border-top-color:#2563eb; border-radius:50%; animation:busy-spin 0.9s linear infinite;'></div>"
            "<div style='color:#1e293b; font-size:1.2rem; line-height:1.5;'>"
            f"<b>{msg}</b><br>"
            f"Running on {DEVICE.type.upper()} - it's working, please wait a little...</div></div>",
            unsafe_allow_html=True,
        )

    show(message)
    try:
        yield show
    finally:
        box.empty()

# -------------------------
# UI
# -------------------------
missing = [p for p in [VIT_WEIGHTS, HYBRID_WEIGHTS, RESNET_WEIGHTS] if not os.path.exists(p)]
if missing:
    st.error("Missing weight files:")
    for p in missing:
        st.write(f"- {p}")
    st.stop()

models_dict = load_models()
test_ds = load_test_dataset()

st.write(f"Running on: `{DEVICE}`")

# -------------------------
# The 3 sections, shown up-front as tabs
# -------------------------
st.markdown(
    """
    <style>
    div[data-baseweb="tab-list"] { gap: 0.6rem; }
    div[data-baseweb="tab-highlight"] { display: none; }
    button[data-baseweb="tab"] {
        flex: 1;
        height: auto;
        padding: 0.85rem 1rem;
        background: #f1f5f9;
        border: 1.5px solid #cbd5e1;
        border-radius: 10px;
    }
    button[data-baseweb="tab"] p {
        font-size: 1.1rem !important;
        font-weight: 700 !important;
        color: #1e293b !important;
        margin: 0;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(90deg, #1d4ed8, #2563eb);
        border-color: #1d4ed8;
        box-shadow: 0 4px 14px rgba(37,99,235,0.35);
    }
    button[data-baseweb="tab"][aria-selected="true"] p { color: #ffffff !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "🖼️ 1) Single Test Image Prediction (All Models)",
    "✅ 2) Correct vs Incorrect Visualizations",
    "📊 3) Quick 3-Model Comparison on Same Subset",
])

with tab1:
    # Single image demo (all 3 models together)
    sample_idx = st.number_input("Test image index", min_value=0, max_value=len(test_ds)-1, value=0, step=1)
    img_t, y_true = test_ds[int(sample_idx)]

    vit_pred, vit_conf, vit_probs = predict_one(models_dict["ViT"], img_t)
    cnn_pred, cnn_conf, cnn_probs = predict_one(models_dict["HybridCNNMLP"], img_t)
    res_pred, res_conf, res_probs = predict_one(models_dict["ResNetTL"], img_t)

    col1, col2 = st.columns([1, 3])
    with col1:
        st.image(
            denormalize(img_t).permute(1, 2, 0).numpy(),
            caption=f"Index {sample_idx}",
            width=200
        )
    with col2:
        st.write(f"**True:** {CLASS_NAMES[y_true]}")
        st.write(f"**Predicted ViT:** {CLASS_NAMES[vit_pred]}")
        st.write(f"**Predicted CNN:** {CLASS_NAMES[cnn_pred]}")
        st.write(f"**Predicted ResNet:** {CLASS_NAMES[res_pred]}")

        all_pred_df = pd.DataFrame({
            "Model": ["ViT", "HybridCNNMLP", "ResNetTL"],
            "Prediction": [CLASS_NAMES[vit_pred], CLASS_NAMES[cnn_pred], CLASS_NAMES[res_pred]],
            "Pred Prob": [float(vit_conf), float(cnn_conf), float(res_conf)],
            "True Class Prob": [
                float(vit_probs[y_true]),
                float(cnn_probs[y_true]),
                float(res_probs[y_true]),
            ],
            "Correct?": [
                "Yes" if vit_pred == y_true else "No",
                "Yes" if cnn_pred == y_true else "No",
                "Yes" if res_pred == y_true else "No",
            ]
        })
        st.table(all_pred_df)

with tab2:
    c_ev1, c_ev2, c_ev3 = st.columns(3)
    with c_ev1:
        eval_n = st.slider("Evaluation subset size", 100, 2500, 1000, step=100, key="eval_subset_n")
    with c_ev2:
        show_n = st.slider("How many samples to visualize", 6, 20, 8)
    with c_ev3:
        images_per_row = st.slider("Images per row", 3, 6, 4, step=1)

    # Evaluate subset
    if st.button("Run Evaluation on Subset (All 3 Models)"):
        results = {}
        with busy_indicator("Evaluating the models...") as show:
            for i, (name, model) in enumerate(models_dict.items(), start=1):
                show(f"Evaluating {name} ({i}/{len(models_dict)}) on {eval_n} images...")
                results[name] = evaluate_subset(model, test_ds, eval_n)

        tabs = st.tabs(list(models_dict.keys()))
        for tab, name in zip(tabs, models_dict.keys()):
            with tab:
                acc, elapsed, correct_rows, wrong_rows = results[name]

                st.success(f"{name} Accuracy on {eval_n} samples: {acc:.2f}% | Time: {elapsed:.2f}s")

                c1, c2 = st.columns(2)
                with c1:
                    st.write(f"Correct predictions: {len(correct_rows)}")
                with c2:
                    st.write(f"Incorrect predictions: {len(wrong_rows)}")

                render_prediction_grid(
                    correct_rows,
                    test_ds,
                    "Correctly Classified Samples",
                    CLASS_NAMES,
                    images_per_row=images_per_row,
                    max_items=show_n,
                )

                render_prediction_grid(
                    wrong_rows,
                    test_ds,
                    "Incorrectly Classified Samples",
                    CLASS_NAMES,
                    images_per_row=images_per_row,
                    max_items=show_n,
                )

with tab3:
    subset_n = st.slider("Evaluation subset size", 100, 2500, 1000, step=100, key="compare_subset_n")

    # Quick multi-model compare on same subset
    if st.button("Compare All 3 Models"):
        idxs = random.sample(range(len(test_ds)), min(subset_n, len(test_ds)))
        result_rows = []

        with busy_indicator("Comparing the models...") as show:
            for i, (name, model) in enumerate(models_dict.items(), start=1):
                show(f"Testing {name} ({i}/{len(models_dict)}) on {len(idxs)} images...")
                correct = 0
                t0 = time.perf_counter()
                for idx in idxs:
                    x, y = test_ds[idx]
                    pred, _, _ = predict_one(model, x)
                    if pred == y:
                        correct += 1
                elapsed = time.perf_counter() - t0
                result_rows.append({
                    "model": name,
                    "accuracy_%": 100.0 * correct / len(idxs),
                    "time_sec": elapsed,
                    "avg_ms_per_image": 1000.0 * elapsed / len(idxs)
                })

        df = pd.DataFrame(result_rows).sort_values("accuracy_%", ascending=False)
        st.dataframe(df)

        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].bar(df["model"], df["accuracy_%"])
        ax[0].set_title("Accuracy (%)")
        ax[0].set_ylim(0, 100)

        ax[1].bar(df["model"], df["avg_ms_per_image"])
        ax[1].set_title("Inference Speed (ms/image)")
        plt.tight_layout()
        st.pyplot(fig)