"""
streamlit_app.py – English → Urdu NMT
ChatGPT‑style UI | Tries GPU first, falls back to CPU if OOM.
"""

import os
import math
import re
import unicodedata
from pathlib import Path

import torch
import torch.nn as nn
import streamlit as st
import sentencepiece as spm

# Silence Streamlit's file-watcher warning about torch.classes (harmless, but noisy)
torch.classes.__path__ = []

# ------------------------------------------------------------------
# 1. CONFIGURATION (exact copy of training)
# ------------------------------------------------------------------
class Config:
    TOKENIZER_MODEL = './tokenizer/joint_spm.model'
    CHECKPOINT      = './checkpoints/best_model.pt'
    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3
    MAX_SEQ_LEN = 128
    D_MODEL     = 128
    N_LAYERS    = 3
    N_HEADS     = 4
    D_FF        = 256
    DROPOUT     = 0.3

cfg = Config()

# ------------------------------------------------------------------
# 1b. PAGE SWITCH – the CIFAR page lives in streamlit_cifar.py
#     (no pages/ folder needed; the two files are connected directly)
#     Must run BEFORE st.set_page_config so each page sets its own config.
# ------------------------------------------------------------------
if st.session_state.get("page") == "classification":
    import runpy
    runpy.run_path(
        str(Path(__file__).resolve().parent / "streamlit_cifar.py"),
        run_name="__main__",
    )
    st.stop()

# ------------------------------------------------------------------
# 2. VERY FIRST STREAMLIT COMMAND – set page config
# ------------------------------------------------------------------
st.set_page_config(page_title="English → Urdu Translator", layout="wide")

# ------------------------------------------------------------------
# NAV BAR STYLES (shared)
# ------------------------------------------------------------------
NAV_CSS = """
<style>
/* Hide default sidebar toggle & hamburger */
button[kind="header"] {display: none !important;}
[data-testid="collapsedControl"] {display: none !important;}

/* Tighten page top padding */
.block-container {
    padding-top: 4.5rem !important;
    padding-bottom: 1.2rem !important;
}

/* ── Gradient bar = the nav row itself (buttons sit INSIDE it, centred) ── */
.block-container div[data-testid="stHorizontalBlock"]:has(button) {
    background: linear-gradient(90deg, #1d4ed8 0%, #2563eb 50%, #dc2626 100%);
    border-radius: 12px;
    min-height: 140px;
    padding: 1.5rem 1rem;
    align-items: center !important;
    margin-bottom: 1rem;
}

/* ── Nav buttons ── */
div[data-testid="stButton"] > button {
    border-radius: 10px;
    padding: 0.6rem 1.4rem;
    font-weight: 700;
    font-size: 1.1rem;
    letter-spacing: 0.01em;
    transition: all 0.15s ease;
    white-space: nowrap;
}

/* ── INACTIVE tab: subtle on the bar ── */
div[data-testid="stButton"] > button[kind="secondary"] {
    background: rgba(255,255,255,0.18) !important;
    border: 1.5px solid rgba(255,255,255,0.45) !important;
    color: #ffffff !important;
    box-shadow: none;
}
div[data-testid="stButton"] > button[kind="secondary"]:hover {
    background: rgba(255,255,255,0.32) !important;
}

/* ── ACTIVE tab: bright white pill, clearly selected ── */
div[data-testid="stButton"] > button[kind="primary"] {
    background: #ffffff !important;
    border: 2.5px solid #ffffff !important;
    color: #1d3a8a !important;
    box-shadow: 0 4px 18px rgba(0,0,0,0.28);
    font-weight: 800;
}

/* ── Sidebar styling ── */
section[data-testid="stSidebar"] {
    background: #0f172a !important;
    width: 350px !important;
    min-width: 350px !important;
    max-width: 350px !important;
}
section[data-testid="stSidebar"] > div {
    width: 350px !important;
}

/* ── Chat input: wide, centred, not full-length ── */
[data-testid="stChatInput"] {
    width: 100% !important;
    max-width: 1350px !important;
    margin-left: auto !important;
    margin-right: auto !important;
}
[data-testid="stChatInput"] > div {
    min-height: 76px !important;
    align-items: center !important;
    border-radius: 14px !important;
}
[data-testid="stChatInput"] textarea {
    font-size: 1.25rem !important;
    min-height: 52px !important;
    padding-top: 0.9rem !important;
    padding-bottom: 0.9rem !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    font-size: 1.25rem !important;
}
section[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}
section[data-testid="stSidebar"] .stButton > button {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
    padding: 0.5rem 0.9rem !important;
    font-size: 1.05rem !important;
    text-align: left !important;
    width: 100% !important;
    margin-top: 0 !important;
    transform: none !important;
    box-shadow: none !important;
    font-weight: 500 !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #2d3f58 !important;
    border-color: #4b6cb7 !important;
}
/* New Chat button stands out */
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg,#1d4ed8,#2563eb) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 1.1rem !important;
    box-shadow: 0 3px 10px rgba(37,99,235,0.4) !important;
    transform: none !important;
}
</style>
"""

def render_top_nav(current_page: str):
    st.markdown(NAV_CSS, unsafe_allow_html=True)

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

render_top_nav("translation")

# ------------------------------------------------------------------
# 3. DEVICE SELECTION
# ------------------------------------------------------------------
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    try:
        _ = torch.zeros(1).cuda()
        DEVICE = torch.device('cuda')
    except RuntimeError:
        DEVICE = torch.device('cpu')
else:
    DEVICE = torch.device('cpu')

# ------------------------------------------------------------------
# 4. MODEL DEFINITION
# ------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:d_model//2])
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        B, L, D = x.shape
        return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, Q, K, V, mask=None):
        B = Q.size(0)
        Q = self.split_heads(self.W_q(Q))
        K = self.split_heads(self.W_k(K))
        V = self.split_heads(self.W_v(V))
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.n_heads * self.head_dim)
        return self.W_o(out)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.drop(self.self_attn(x, x, x, src_mask)))
        x = self.norm2(x + self.ff(x))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.cross_attn = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask, trg_mask):
        x = self.norm1(x + self.drop(self.self_attn(x, x, x, trg_mask)))
        x = self.norm2(x + self.drop(self.cross_attn(x, enc_out, enc_out, src_mask)))
        x = self.norm3(x + self.ff(x))
        return x

class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, dropout, max_len):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=cfg.PAD_ID)
        self.pos = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask):
        x = self.pos(self.embed(x) * math.sqrt(self.embed.embedding_dim))
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, dropout, max_len):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=cfg.PAD_ID)
        self.pos = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x, enc_out, src_mask, trg_mask):
        x = self.pos(self.embed(x) * math.sqrt(self.embed.embedding_dim))
        for layer in self.layers:
            x = layer(x, enc_out, src_mask, trg_mask)
        return self.fc_out(self.norm(x))

class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, dropout, max_len):
        super().__init__()
        self.encoder = Encoder(vocab_size, d_model, n_layers, n_heads, d_ff, dropout, max_len)
        self.decoder = Decoder(vocab_size, d_model, n_layers, n_heads, d_ff, dropout, max_len)

    def make_src_mask(self, src):
        return (src != cfg.PAD_ID).unsqueeze(1).unsqueeze(2)

    def make_trg_mask(self, trg):
        B, T = trg.shape
        pad_mask = (trg != cfg.PAD_ID).unsqueeze(1).unsqueeze(2)
        sub_mask = torch.tril(torch.ones(T, T, device=trg.device)).bool()
        return pad_mask & sub_mask

    def forward(self, src, trg):
        src_mask = self.make_src_mask(src)
        trg_mask = self.make_trg_mask(trg)
        enc_out = self.encoder(src, src_mask)
        return self.decoder(trg, enc_out, src_mask, trg_mask)

# ------------------------------------------------------------------
# 5. TEXT CLEANING
# ------------------------------------------------------------------
def clean_english(text: str) -> str:
    text = text.lower()
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r"[^a-z0-9\s']", ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ------------------------------------------------------------------
# 6. TOKENIZER + ENCODING
# ------------------------------------------------------------------
sp = spm.SentencePieceProcessor()
sp.Load(cfg.TOKENIZER_MODEL)

def encode_sentence(text: str, max_len: int):
    ids = sp.EncodeAsIds(text)
    ids = [cfg.BOS_ID] + ids[:max_len-2] + [cfg.EOS_ID]
    ids += [cfg.PAD_ID] * (max_len - len(ids))
    return ids

# ------------------------------------------------------------------
# 7. BEAM SEARCH
# ------------------------------------------------------------------
@torch.no_grad()
def beam_search_decode(model, src_tensor, max_len=80, beam_size=4,
                       length_penalty=0.8, repetition_penalty=1.2):
    model.eval()
    src = src_tensor.unsqueeze(0).to(DEVICE)
    src_mask = model.make_src_mask(src)
    enc_out = model.encoder(src, src_mask)

    beams = [(0.0, [cfg.BOS_ID])]

    for _ in range(max_len):
        candidates = []
        for score, tokens in beams:
            if tokens[-1] == cfg.EOS_ID:
                norm_score = score / (len(tokens) ** length_penalty)
                candidates.append((score, tokens, norm_score))
                continue

            trg = torch.tensor([tokens], dtype=torch.long, device=DEVICE)
            trg_mask = model.make_trg_mask(trg)
            out = model.decoder(trg, enc_out, src_mask, trg_mask)
            log_probs = torch.log_softmax(out[:, -1, :], dim=-1).squeeze(0)

            for tok in set(tokens):
                log_probs[tok] /= repetition_penalty

            top_probs, top_ids = log_probs.topk(beam_size)
            for prob, tok in zip(top_probs.tolist(), top_ids.tolist()):
                new_tokens = tokens + [tok]
                norm_score = (score + prob) / (len(new_tokens) ** length_penalty)
                candidates.append((score + prob, new_tokens, norm_score))

        if not candidates:
            break

        beams = sorted(candidates, key=lambda x: x[2], reverse=True)[:beam_size]
        beams = [(score, tokens) for score, tokens, _ in beams]
        if all(b[1][-1] == cfg.EOS_ID for b in beams):
            break

    return beams[0][1]

def translate_sentence(model, sentence, max_len=80, beam_size=4):
    cleaned = clean_english(sentence)
    src_ids = encode_sentence(cleaned, cfg.MAX_SEQ_LEN)
    src_tensor = torch.tensor(src_ids, dtype=torch.long)
    pred_ids = beam_search_decode(model, src_tensor, max_len=max_len, beam_size=beam_size)
    special = {cfg.PAD_ID, cfg.BOS_ID, cfg.EOS_ID, cfg.UNK_ID}
    filtered = [tok for tok in pred_ids if tok not in special]
    return sp.DecodeIds(filtered) if filtered else ""

# ------------------------------------------------------------------
# 8. LOAD MODEL (cached)
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    model = Transformer(
        vocab_size=sp.GetPieceSize(),
        d_model=cfg.D_MODEL,
        n_layers=cfg.N_LAYERS,
        n_heads=cfg.N_HEADS,
        d_ff=cfg.D_FF,
        dropout=cfg.DROPOUT,
        max_len=cfg.MAX_SEQ_LEN,
    ).to(DEVICE)
    checkpoint = torch.load(cfg.CHECKPOINT, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model

model = load_model()

# ------------------------------------------------------------------
# 9. SESSION STATE – chat history & saved sessions
# ------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "saved_chats" not in st.session_state:
    # List of {"title": str, "messages": list}
    st.session_state.saved_chats = []

if "active_chat_idx" not in st.session_state:
    st.session_state.active_chat_idx = None   # None = brand-new, empty chat

# Read the input first so a new chat shows up in the sidebar immediately
prompt = st.chat_input("Enter English text…")

if prompt:
    # First message of a new chat -> create its sidebar entry right away.
    # The entry shares the SAME list object as st.session_state.messages,
    # so every later message is saved into it automatically (no copies).
    if st.session_state.active_chat_idx is None:
        title = prompt[:30] + ("…" if len(prompt) > 30 else "")
        st.session_state.saved_chats.append(
            {"title": title, "messages": st.session_state.messages}
        )
        st.session_state.active_chat_idx = len(st.session_state.saved_chats) - 1

    st.session_state.messages.append({"role": "user", "content": prompt})

# ------------------------------------------------------------------
# 10. SIDEBAR – new chat & recent chats
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<h2 style='font-size:1.35rem; font-weight:800; color:#93c5fd; "
        "margin-bottom:0.2rem;'>💬 Chat History</h2>",
        unsafe_allow_html=True,
    )

    # ── New Chat button ──────────────────────────────────────────
    if st.button("＋ New Chat", type="primary", use_container_width=True):
        # Chats are already saved as you type, so just start a fresh one
        st.session_state.messages = []
        st.session_state.active_chat_idx = None
        st.rerun()

    # ── Device indicator (above Recent Chats) ───────────────────
    device_icon = "🟢" if DEVICE.type == "cuda" else "🟡"
    st.markdown(
        f"<p style='color:#64748b; font-size:0.95rem; margin:0.6rem 0 0.2rem 0;'>"
        f"{device_icon} Running on <b>{DEVICE.type.upper()}</b></p>",
        unsafe_allow_html=True,
    )

    st.markdown("<hr style='border-color:#1e293b; margin:0.6rem 0;'>", unsafe_allow_html=True)

    # ── Recent chats (listed below New Chat, newest first) ───────
    st.markdown(
        "<p style='font-size:0.9rem; font-weight:700; letter-spacing:0.08em; "
        "text-transform:uppercase; margin:0.2rem 0 0.6rem 0;'>Recent Chats</p>",
        unsafe_allow_html=True,
    )

    if st.session_state.saved_chats:
        for i, chat in enumerate(reversed(st.session_state.saved_chats)):
            real_idx = len(st.session_state.saved_chats) - 1 - i
            label = f"🗨 {chat['title']}"
            if st.button(label, key=f"chat_{real_idx}", use_container_width=True):
                st.session_state.messages = chat["messages"]
                st.session_state.active_chat_idx = real_idx
                st.rerun()

        # Highlight the chat that is currently open
        active = st.session_state.active_chat_idx
        if active is not None:
            st.markdown(
                f"<style>section[data-testid='stSidebar'] div.st-key-chat_{active} button "
                "{background:#1e3a8a !important; border-color:#3b82f6 !important;}</style>",
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            "<p style='color:#475569; font-size:1rem; margin-top:0.5rem;'>"
            "No saved chats yet.<br>Start typing to begin!</p>",
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------
# 11. MAIN CHAT UI
# ------------------------------------------------------------------
st.title("🌐 English → Urdu Neural Machine Translation")
st.markdown(
    "<p style='color:#64748b; margin-top:-0.6rem; font-size:1.15rem;'>"
    "Type your English sentence below. The Urdu translation will appear right-aligned.</p>",
    unsafe_allow_html=True,
)

# Display conversation history (includes the message just submitted)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        align = "left" if msg["role"] == "user" else "right"
        direction = "ltr" if msg["role"] == "user" else "rtl"
        size = "24px" if msg["role"] == "user" else "26px"
        st.markdown(
            f'<div style="text-align:{align}; direction:{direction}; font-size:{size}">'
            f'{msg["content"]}</div>',
            unsafe_allow_html=True,
        )

# Translate the new prompt and show the Urdu reply
if prompt:
    with st.spinner("Translating…"):
        translation = translate_sentence(model, prompt, max_len=80, beam_size=4)

    st.session_state.messages.append({"role": "assistant", "content": translation})
    with st.chat_message("assistant"):
        st.markdown(
            f'<div style="text-align:right; direction:rtl; font-size:26px">{translation}</div>',
            unsafe_allow_html=True,
        )