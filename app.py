"""
app.py  —  Chatbot 4 Pilar Kebangsaan
Jalankan: streamlit run app.py
"""

import streamlit as st
import uuid
import time
from pathlib import Path

# ── Page config (HARUS paling pertama) ────────────────────────────────────────
st.set_page_config(
    page_title="Chatbot 4 Pilar",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Local imports ──────────────────────────────────────────────────────────────
import database as db
from nlp_engine import ChatbotEngine, PILAR_COLORS, PILAR_ICONS

BASE_DIR     = Path(__file__).parent
DATASET_PATH = BASE_DIR / 'data' / 'dataset.json'

# ══════════════════════════════════════════════════════════════════════════════
# CSS KUSTOM
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Hide default Streamlit chrome ── */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }

/* ── Sembunyikan tombol collapse bawaan Streamlit ─────────────────────────── */
/* Kita ganti dengan tombol custom kita sendiri */
[data-testid="collapsedControl"] {
    display: none !important;
}

/* ── FLOATING SIDEBAR TOGGLE BUTTON ──────────────────────────────────────── */
/* Tombol ini selalu terlihat, baik saat sidebar terbuka maupun tertutup */
#sidebar-toggle-btn {
    position: fixed;
    top: 14px;
    left: 14px;
    z-index: 99999;
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background: #1a237e;
    border: none;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 2px 12px rgba(26,35,126,0.35);
    transition: background 0.2s, transform 0.15s;
    color: white;
    font-size: 18px;
    line-height: 1;
}
#sidebar-toggle-btn:hover {
    background: #283593;
    transform: scale(1.06);
}

/* ── SIDEBAR ──────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a237e 0%, #283593 60%, #1565C0 100%);
    padding-top: 0 !important;
    min-width: 260px !important;
    max-width: 260px !important;
    transition: all 0.3s ease;
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 12px;
}
/* Semua teks di sidebar jadi putih */
[data-testid="stSidebar"],
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stCaption {
    color: white !important;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.2) !important;
}

/* ── SIDEBAR HEADER ───────────────────────────────────────────────────────── */
.sb-header {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 14px 16px 10px 16px;
    border-bottom: 1px solid rgba(255,255,255,0.15);
    margin-bottom: 8px;
}
.sb-header .sb-logo {
    font-size: 28px;
    line-height: 1;
}
.sb-header .sb-title {
    font-size: 1rem;
    font-weight: 700;
    color: white !important;
    line-height: 1.2;
}
.sb-header .sb-subtitle {
    font-size: 0.72rem;
    color: rgba(255,255,255,0.7) !important;
    margin-top: 2px;
}

/* ── SIDEBAR NAV PILLS ────────────────────────────────────────────────────── */
.nav-section-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: rgba(255,255,255,0.5) !important;
    text-transform: uppercase;
    padding: 12px 16px 4px 16px;
}
.nav-pill {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 9px 16px;
    border-radius: 10px;
    margin: 2px 8px;
    cursor: pointer;
    font-size: 0.9rem;
    font-weight: 500;
    color: rgba(255,255,255,0.85) !important;
    transition: all 0.18s ease;
    text-decoration: none;
    border: none;
    background: transparent;
    width: calc(100% - 16px);
    text-align: left;
}
.nav-pill:hover {
    background: rgba(255,255,255,0.12);
    color: white !important;
}
.nav-pill.active {
    background: rgba(255,255,255,0.18);
    color: white !important;
    font-weight: 700;
    box-shadow: inset 3px 0 0 rgba(255,255,255,0.6);
}
.nav-pill .nav-icon {
    font-size: 1.1rem;
    width: 22px;
    text-align: center;
    flex-shrink: 0;
}

/* ── SIDEBAR PILAR BADGE ──────────────────────────────────────────────────── */
.sb-pilar-item {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 5px 16px;
    font-size: 0.82rem;
    color: rgba(255,255,255,0.9) !important;
}
.sb-pilar-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

/* ── SIDEBAR SESSION BOX ──────────────────────────────────────────────────── */
.sb-session-box {
    background: rgba(255,255,255,0.08);
    border-radius: 10px;
    padding: 10px 14px;
    margin: 8px;
    border: 1px solid rgba(255,255,255,0.12);
}
.sb-session-box .sb-session-label {
    font-size: 0.7rem;
    color: rgba(255,255,255,0.55) !important;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.sb-session-box .sb-session-val {
    font-size: 0.88rem;
    color: white !important;
    font-weight: 600;
    margin-top: 2px;
    font-family: monospace;
}

/* ── SIDEBAR STATUS BADGE ─────────────────────────────────────────────────── */
.sb-status {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 6px 16px;
    font-size: 0.76rem;
    color: rgba(255,255,255,0.7) !important;
}
.sb-status-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: #69F0AE;
    box-shadow: 0 0 6px #69F0AE;
    flex-shrink: 0;
}

/* ── SIDEBAR ACTION BUTTONS ───────────────────────────────────────────────── */
[data-testid="stSidebar"] .stButton button {
    background: rgba(255,255,255,0.12) !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
    color: white !important;
    border-radius: 10px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    padding: 6px 10px !important;
    transition: all 0.18s !important;
}
[data-testid="stSidebar"] .stButton button:hover {
    background: rgba(255,255,255,0.22) !important;
    border-color: rgba(255,255,255,0.35) !important;
}

/* ── SIDEBAR TEXT INPUT ───────────────────────────────────────────────────── */
[data-testid="stSidebar"] .stTextInput input {
    background: rgba(255,255,255,0.1) !important;
    border: 1px solid rgba(255,255,255,0.25) !important;
    border-radius: 8px !important;
    color: white !important;
    font-size: 0.85rem !important;
    padding: 6px 10px !important;
}
[data-testid="stSidebar"] .stTextInput input::placeholder {
    color: rgba(255,255,255,0.4) !important;
}
[data-testid="stSidebar"] .stTextInput input:focus {
    border-color: rgba(255,255,255,0.5) !important;
    box-shadow: 0 0 0 2px rgba(255,255,255,0.12) !important;
}

/* ── MAIN CONTENT area — beri padding kiri supaya tidak ketutup tombol toggle */
.main .block-container {
    padding-top: 2rem !important;
    padding-left: 2.5rem !important;
}

/* ── CHAT BUBBLE USER ─────────────────────────────────────────────────────── */
.chat-bubble-user {
    background: linear-gradient(135deg, #1565C0, #1976D2);
    color: white;
    padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    margin: 6px 0 6px 22%;
    max-width: 76%;
    float: right;
    clear: both;
    font-size: 0.93rem;
    line-height: 1.55;
    word-wrap: break-word;
    box-shadow: 0 2px 8px rgba(21,101,192,0.25);
}

/* ── CHAT BUBBLE BOT ──────────────────────────────────────────────────────── */
.chat-bubble-bot {
    background: #FAFAFA;
    color: #212121;
    padding: 12px 16px;
    border-radius: 18px 18px 18px 4px;
    margin: 6px 22% 6px 0;
    max-width: 76%;
    float: left;
    clear: both;
    font-size: 0.93rem;
    line-height: 1.6;
    word-wrap: break-word;
    border: 1px solid #E8E8E8;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}

/* ── BADGE & CONFIDENCE ───────────────────────────────────────────────────── */
.pilar-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.73rem;
    font-weight: 600;
    margin-top: 6px;
}
.conf-high { color: #2E7D32; font-weight: 600; }
.conf-mid  { color: #F57F17; font-weight: 600; }
.conf-low  { color: #E65100; font-weight: 600; }
.conf-bad  { color: #B71C1C; font-weight: 600; }
.clearfix::after { content: ""; display: table; clear: both; }

/* ── MAIN INPUT ───────────────────────────────────────────────────────────── */
.stTextInput input {
    border-radius: 24px !important;
    border: 2px solid #1565C0 !important;
    padding: 10px 20px !important;
    font-size: 1rem !important;
}
.stTextInput input:focus {
    border-color: #0D47A1 !important;
    box-shadow: 0 0 0 3px rgba(21,101,192,0.15) !important;
}

/* ── MAIN BUTTONS ─────────────────────────────────────────────────────────── */
.stButton > button {
    border-radius: 24px !important;
    background: #1565C0 !important;
    color: white !important;
    font-weight: 600 !important;
    border: none !important;
    padding: 8px 24px !important;
    transition: all 0.18s !important;
}
.stButton > button:hover { background: #0D47A1 !important; }
</style>
""", unsafe_allow_html=True)


# ── JavaScript: floating toggle sidebar button ─────────────────────────────
st.markdown("""
<script>
// Inject floating sidebar toggle button ke DOM
(function injectToggle() {
    function doInject() {
        if (document.getElementById('sidebar-toggle-btn')) return;

        var btn = document.createElement('button');
        btn.id = 'sidebar-toggle-btn';
        btn.title = 'Buka / Tutup Sidebar';
        btn.innerHTML = '&#9776;'; // hamburger ☰

        btn.addEventListener('click', function() {
            // Cari tombol collapse/expand bawaan Streamlit lalu klik
            var collapseBtn = document.querySelector('[data-testid="collapsedControl"]')
                           || document.querySelector('button[kind="header"]')
                           || document.querySelector('.css-1vq4p4l');
            if (collapseBtn) {
                collapseBtn.click();
            } else {
                // Fallback: toggle kelas sidebar secara langsung
                var sidebar = document.querySelector('[data-testid="stSidebar"]');
                if (sidebar) {
                    sidebar.style.display =
                        (sidebar.style.display === 'none') ? '' : 'none';
                }
            }
        });

        document.body.appendChild(btn);
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', doInject);
    } else {
        doInject();
        // Coba ulang beberapa kali karena Streamlit render async
        setTimeout(doInject, 500);
        setTimeout(doInject, 1500);
    }
})();
</script>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE & DB INIT
# ══════════════════════════════════════════════════════════════════════════════

def init_session():
    db.init_db()
    if 'session_id' not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8].upper()
        st.session_state.username   = 'Pengguna'
        db.create_session(st.session_state.session_id, st.session_state.username)
    if 'messages'       not in st.session_state: st.session_state.messages      = []
    if 'last_bot_id'    not in st.session_state: st.session_state.last_bot_id   = None
    if 'engine_ready'   not in st.session_state: st.session_state.engine_ready  = False
    if 'active_page'    not in st.session_state: st.session_state.active_page   = '💬 Chat'

init_session()


# ══════════════════════════════════════════════════════════════════════════════
# LOAD ENGINE
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_engine():
    engine = ChatbotEngine(str(DATASET_PATH))
    info   = engine.build(force_rebuild=False)
    return engine, info

@st.cache_resource(show_spinner=False)
def load_engine_fresh():
    engine = ChatbotEngine(str(DATASET_PATH))
    info   = engine.build(force_rebuild=True)
    return engine, info

with st.spinner("⏳ Memuat model NLP... (±30 detik pertama kali)"):
    if st.session_state.get('force_rebuild'):
        st.session_state.force_rebuild = False
        engine, build_info = load_engine_fresh()
    else:
        engine, build_info = load_engine()
st.session_state.engine_ready = True


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

NAV_ITEMS = [
    ("💬", "Chat",      "Percakapan dengan chatbot"),
    ("📊", "Analitik",  "Statistik & grafik penggunaan"),
    ("📋", "Riwayat",   "Histori percakapan & export"),
    ("⭐", "Feedback",  "Rating & komentar pengguna"),
    ("ℹ️", "Tentang",   "Dokumentasi & arsitektur"),
]

with st.sidebar:
    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="sb-header">
        <div class="sb-logo">🏛️</div>
        <div>
            <div class="sb-title">Chatbot 4 Pilar</div>
            <div class="sb-subtitle">Kebangsaan Indonesia</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Status model ────────────────────────────────────────────────────────
    if build_info['status'] == 'cached':
        status_text = f"Model cache · {build_info['n_docs']} QnA"
    else:
        status_text = f"Model baru · {build_info['n_docs']} QnA · {build_info.get('elapsed',0)}s"
    st.markdown(f"""
    <div class="sb-status">
        <div class="sb-status-dot"></div>
        <span>{status_text}</span>
    </div>
    """, unsafe_allow_html=True)

    # ── Navigasi ─────────────────────────────────────────────────────────────
    st.markdown('<div class="nav-section-label">Menu Utama</div>', unsafe_allow_html=True)

    for icon, label, desc in NAV_ITEMS:
        full_label = f"{icon} {label}"
        is_active  = st.session_state.active_page == full_label
        active_cls = "active" if is_active else ""
        # Render pill visual
        st.markdown(f"""
        <div style="margin:2px 8px;">
            <div class="nav-pill {active_cls}"
                 style="{'background:rgba(255,255,255,0.18);font-weight:700;box-shadow:inset 3px 0 0 rgba(255,255,255,0.6);' if is_active else ''}">
                <span class="nav-icon">{icon}</span>
                <span>{label}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        # Tombol transparan di atas pill (Streamlit way)
        if st.button(f"{icon} {label}", key=f"nav_{label}", use_container_width=True,
                     help=desc):
            st.session_state.active_page = full_label
            st.rerun()

    # Hilangkan tombol asli (tersembunyi di bawah pill visual)
    st.markdown("""
    <style>
    /* Sembunyikan teks tombol nav asli (sudah ada pill di atasnya) */
    [data-testid="stSidebar"] .stButton > button {
        margin-top: -46px !important;
        opacity: 0 !important;
        height: 40px !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Info sesi ────────────────────────────────────────────────────────────
    st.markdown('<div class="nav-section-label">Sesi Aktif</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="sb-session-box">
        <div class="sb-session-label">Session ID</div>
        <div class="sb-session-val">#{st.session_state.session_id}</div>
    </div>
    """, unsafe_allow_html=True)

    username_input = st.text_input(
        "Nama", value=st.session_state.username,
        key="uname_input", placeholder="Masukkan nama Anda"
    )
    if username_input != st.session_state.username:
        st.session_state.username = username_input

    st.divider()

    # ── Pilar legend ─────────────────────────────────────────────────────────
    st.markdown('<div class="nav-section-label">Pilar Kebangsaan</div>', unsafe_allow_html=True)
    for pilar, icon in PILAR_ICONS.items():
        color = PILAR_COLORS[pilar]
        st.markdown(f"""
        <div class="sb-pilar-item">
            <div class="sb-pilar-dot" style="background:{color};box-shadow:0 0 5px {color}88;"></div>
            <span>{icon} {pilar}</span>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # ── Action buttons ───────────────────────────────────────────────────────
    st.markdown('<div class="nav-section-label">Aksi</div>', unsafe_allow_html=True)
    # Override styling untuk tombol aksi (visible, bukan transparan)
    st.markdown("""
    <style>
    div[data-testid="stSidebar"] div[data-testid="column"] .stButton > button {
        margin-top: 0 !important;
        opacity: 1 !important;
        height: auto !important;
    }
    </style>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("🗑️ Reset", use_container_width=True, help="Hapus riwayat chat sesi ini"):
            st.session_state.messages     = []
            st.session_state.last_bot_id  = None
            st.rerun()
    with c2:
        if st.button("🔄 Rebuild", use_container_width=True, help="Bangun ulang index NLP"):
            st.cache_resource.clear()
            st.session_state.force_rebuild = True
            st.rerun()

    # ── Jumlah pesan sesi ini ────────────────────────────────────────────────
    n_msg = len([m for m in st.session_state.messages if m['role'] == 'user'])
    st.markdown(f"""
    <div style="padding:8px 16px 4px 16px;font-size:0.76rem;color:rgba(255,255,255,0.5);">
        {n_msg} pertanyaan di sesi ini
    </div>
    """, unsafe_allow_html=True)


# Ambil halaman aktif
page = st.session_state.active_page


# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _render_pilar_badge(pilar: str) -> str:
    if pilar and pilar != '-' and pilar in PILAR_COLORS:
        color = PILAR_COLORS[pilar]
        icon  = PILAR_ICONS.get(pilar, '')
        return (f'<span class="pilar-badge" '
                f'style="background:{color}20;color:{color};border:1px solid {color}55">'
                f'{icon} {pilar}</span>')
    return ''

def _conf_html(label: str, score: float) -> str:
    cls = {'Tinggi':'conf-high','Sedang':'conf-mid','Rendah':'conf-low'}.get(label,'conf-bad')
    return f'<span class="{cls}">▲ {label} ({score:.3f})</span>'


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CHAT
# ══════════════════════════════════════════════════════════════════════════════

def render_chat_page():
    st.markdown("## 💬 Chat dengan 4 Pilar AI")
    st.caption("Tanyakan apa saja seputar Pancasila, UUD 1945, NKRI, dan Bhinneka Tunggal Ika")

    # ── Riwayat chat ────────────────────────────────────────────────────────
    with st.container():
        if not st.session_state.messages:
            st.markdown("""
            <div style="text-align:center;padding:48px 0 32px;color:#9E9E9E">
                <div style="font-size:3.5rem">🏛️</div>
                <div style="font-size:1.15rem;font-weight:600;margin-top:10px;color:#616161">
                    Selamat datang!
                </div>
                <div style="font-size:0.9rem;margin-top:6px">
                    Tanya saya tentang 4 Pilar Kebangsaan Indonesia
                </div>
                <div style="margin-top:18px;font-size:0.83rem;color:#BDBDBD">
                    💡 Contoh: <em>"Apa bunyi sila pertama Pancasila?"</em>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for msg in st.session_state.messages:
                if msg['role'] == 'user':
                    st.markdown(
                        f'<div class="clearfix">'
                        f'<div class="chat-bubble-user">👤 {msg["content"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                else:
                    badge = _render_pilar_badge(msg.get('pilar', ''))
                    conf  = _conf_html(msg.get('confidence', ''), msg.get('score', 0))
                    st.markdown(
                        f'<div class="clearfix">'
                        f'<div class="chat-bubble-bot">'
                        f'🤖 {msg["content"]}'
                        f'<br><small style="margin-top:6px;display:block">{badge}&nbsp;&nbsp;{conf}</small>'
                        f'</div></div>',
                        unsafe_allow_html=True
                    )

    st.markdown("---")

    # ── Input area ──────────────────────────────────────────────────────────
    col_input, col_send = st.columns([5, 1])
    with col_input:
        user_input = st.text_input(
            "input", key="chat_input",
            label_visibility="collapsed",
            placeholder="Ketik pertanyaan Anda di sini..."
        )
    with col_send:
        send = st.button("Kirim ➤", use_container_width=True)

    # ── Contoh pertanyaan ───────────────────────────────────────────────────
    with st.expander("💡 Contoh pertanyaan — klik untuk langsung tanya", expanded=False):
        examples = [
            ("🦅", "Apa bunyi sila pertama Pancasila?"),
            ("🦅", "Apa lambang masing-masing sila Pancasila?"),
            ("📜", "Berapa kali UUD 1945 diamandemen?"),
            ("📜", "Apa saja hak warga negara dalam UUD 1945?"),
            ("🗺️", "Apa itu NKRI dan mengapa penting?"),
            ("🌸", "Jelaskan arti Bhinneka Tunggal Ika"),
            ("🔗", "Bagaimana hubungan Pancasila dengan UUD 1945?"),
            ("🗺️", "Bagaimana cara bela negara bagi warga sipil?"),
            ("🌸", "Bagaimana menjaga toleransi antar umat beragama?"),
        ]
        cols = st.columns(3)
        for i, (icon, ex) in enumerate(examples):
            with cols[i % 3]:
                if st.button(f"{icon} {ex}", key=f"ex_{i}", use_container_width=True):
                    user_input = ex
                    send = True

    # ── Proses query ─────────────────────────────────────────────────────────
    if send and user_input and user_input.strip():
        query = user_input.strip()

        st.session_state.messages.append({'role': 'user', 'content': query})
        db.save_message(st.session_state.session_id, 'user', query)

        with st.spinner("🔍 Mencari jawaban..."):
            result = engine.query(query, top_k=5)

        bot_text = result['jawaban'] if result['is_relevant'] else (
            "Maaf, saya tidak menemukan jawaban yang relevan. "
            "Saya hanya bisa menjawab pertanyaan seputar "
            "**Pancasila, UUD 1945, NKRI, dan Bhinneka Tunggal Ika**. "
            "Silakan coba pertanyaan lain 🙏"
        )

        st.session_state.messages.append({
            'role': 'bot', 'content': bot_text,
            'pilar': result['pilar'], 'kategori': result['kategori'],
            'confidence': result['confidence'], 'score': result['score'],
        })
        bot_id = db.save_message(
            st.session_state.session_id, 'bot', bot_text,
            pilar=result['pilar'], kategori=result['kategori'],
            confidence=result['confidence'], score=result['score'],
            matched_q=result['pertanyaan_match'],
            pilar_detected=result['pilar_detected'],
            query_proc=result['query_processed'],
        )
        st.session_state.last_bot_id = bot_id
        st.rerun()

    # ── Detail hasil ─────────────────────────────────────────────────────────
    if st.session_state.messages and st.session_state.messages[-1]['role'] == 'bot':
        last = st.session_state.messages[-1]
        with st.expander("🔍 Detail hasil pencarian", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Pilar",      last.get('pilar', '-'))
            c2.metric("Kategori",   last.get('kategori', '-'))
            c3.metric("Confidence", last.get('confidence', '-'))
            c4.metric("Score",      f"{last.get('score', 0):.4f}")

    # ── Rating jawaban ───────────────────────────────────────────────────────
    if st.session_state.last_bot_id and st.session_state.messages:
        with st.expander("⭐ Beri rating jawaban ini", expanded=False):
            rating   = st.slider("Rating (1=Buruk · 5=Sangat Baik)", 1, 5, 3, key="rating_slider")
            komentar = st.text_area("Komentar (opsional)", key="rating_comment", height=80)
            if st.button("Kirim Rating ✅", key="submit_rating"):
                db.save_feedback(
                    st.session_state.last_bot_id,
                    st.session_state.session_id,
                    rating, komentar
                )
                st.success("✅ Terima kasih atas feedback Anda!")
                st.session_state.last_bot_id = None


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALITIK
# ══════════════════════════════════════════════════════════════════════════════

def render_analytics_page():
    import plotly.express as px

    st.markdown("## 📊 Analitik Chatbot")
    summary = db.analytics_summary()
    stats   = engine.stats()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("💬 Total Pesan",  summary['total_pesan'])
    c2.metric("📁 Total Sesi",   summary['total_sesi'])
    c3.metric("📊 Avg Score",    f"{summary['avg_score']:.4f}")
    c4.metric("⭐ Avg Rating",   f"{summary['avg_rating']:.1f}/5")
    c5.metric("📚 Dataset",      f"{stats['total']} QnA")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribusi Pilar Ditanyakan")
        if summary['pilar_dist']:
            df_p = {r['pilar']: r['cnt'] for r in summary['pilar_dist']}
            fig  = px.pie(names=list(df_p.keys()), values=list(df_p.values()),
                          color=list(df_p.keys()), color_discrete_map=PILAR_COLORS, hole=0.4)
            fig.update_layout(margin=dict(t=10,b=10,l=10,r=10), height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Belum ada data chat.")

    with col2:
        st.subheader("Distribusi Confidence")
        if summary['conf_dist']:
            labels = [r['confidence'] for r in summary['conf_dist']]
            values = [r['cnt']        for r in summary['conf_dist']]
            cmap   = {'Tinggi':'#2E7D32','Sedang':'#F57F17','Rendah':'#E65100','Tidak Relevan':'#B71C1C'}
            fig2   = px.bar(x=labels, y=values, color=labels, color_discrete_map=cmap,
                            labels={'x':'Confidence','y':'Jumlah'})
            fig2.update_layout(margin=dict(t=10,b=10,l=10,r=10), height=300, showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Belum ada data chat.")

    st.subheader("Aktivitas Chat Harian")
    if summary['daily']:
        days   = [r['hari'] for r in reversed(summary['daily'])]
        counts = [r['cnt']  for r in reversed(summary['daily'])]
        fig3   = px.bar(x=days, y=counts, labels={'x':'Tanggal','y':'Jumlah Pesan'},
                        color_discrete_sequence=['#1565C0'])
        fig3.update_layout(margin=dict(t=10,b=10,l=10,r=10), height=250)
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Belum ada data chat harian.")

    st.divider()
    st.subheader("📚 Statistik Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total QnA",     stats['total'])
    c2.metric("Kategori Unik", stats['kategori'])
    c3.metric("Vocab TF-IDF",  f"{stats['vocab_size']:,}")

    st.subheader("Distribusi Per Pilar (Dataset)")
    pp  = stats['per_pilar']
    fig4 = px.bar(x=list(pp.keys()), y=list(pp.values()),
                  color=list(pp.keys()), color_discrete_map=PILAR_COLORS,
                  labels={'x':'Pilar','y':'Jumlah QnA'}, text_auto=True)
    fig4.update_layout(margin=dict(t=10,b=10,l=10,r=10), height=280, showlegend=False)
    st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: RIWAYAT
# ══════════════════════════════════════════════════════════════════════════════

def render_history_page():
    import pandas as pd
    st.markdown("## 📋 Riwayat Chat")
    tab1, tab2 = st.tabs(["Sesi Ini", "Semua Sesi"])

    with tab1:
        history = db.get_history(st.session_state.session_id)
        if not history:
            st.info("Belum ada riwayat di sesi ini.")
        else:
            for msg in history:
                if msg['role'] == 'user':
                    st.markdown(f"**👤 User:** {msg['message']}")
                else:
                    pilar_str = f" | 🏷️ {msg['pilar']}" if msg.get('pilar') and msg['pilar'] != '-' else ""
                    conf_str  = f" | 📊 {msg['confidence']} ({msg.get('score',0):.3f})" if msg.get('confidence') else ""
                    st.markdown(f"**🤖 Bot:** {msg['message']}")
                    st.caption(f"⏰ {msg['timestamp']}{pilar_str}{conf_str}")
                st.divider()

    with tab2:
        recent = db.get_recent_chats(limit=100)
        if not recent:
            st.info("Belum ada riwayat.")
        else:
            df       = pd.DataFrame(recent)
            cols_ok  = [c for c in ['timestamp','session_id','role','message','pilar','confidence','score'] if c in df.columns]
            df_show  = df[cols_ok].copy()
            df_show['message'] = df_show['message'].str[:80] + '...'
            st.dataframe(df_show, use_container_width=True, height=400)
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download CSV", csv, "riwayat_chat.csv", "text/csv")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: FEEDBACK
# ══════════════════════════════════════════════════════════════════════════════

def render_feedback_page():
    import pandas as pd
    st.markdown("## ⭐ Feedback Pengguna")
    feedbacks = db.get_feedback_list()
    if not feedbacks:
        st.info("Belum ada feedback.")
        return
    df = pd.DataFrame(feedbacks)
    st.metric("Total Feedback", len(df))
    if 'rating' in df.columns:
        import plotly.express as px
        rc  = df['rating'].value_counts().sort_index()
        fig = px.bar(x=rc.index, y=rc.values, labels={'x':'Rating','y':'Jumlah'},
                     color=rc.index, color_continuous_scale='RdYlGn')
        fig.update_layout(height=250, margin=dict(t=10,b=10,l=10,r=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    show_cols = [c for c in ['timestamp','rating','komentar','pertanyaan','pilar'] if c in df.columns]
    st.dataframe(df[show_cols], use_container_width=True, height=350)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: TENTANG
# ══════════════════════════════════════════════════════════════════════════════

def render_about_page():
    st.markdown("## ℹ️ Tentang Chatbot 4 Pilar")
    st.markdown("""
### 🏛️ Chatbot 4 Pilar Kebangsaan Indonesia

Chatbot ini dirancang untuk menjawab pertanyaan seputar **4 Pilar Kebangsaan Indonesia**
menggunakan teknologi **NLP Klasik** — tanpa API AI eksternal.

---

### ⚙️ Arsitektur Teknis

| Komponen | Detail |
|----------|--------|
| **Stemming** | PySastrawi (algoritma ECS) |
| **Stopword** | Sastrawi + kustom (kata tanya dihapus) |
| **Feature** | TF-IDF unigram+bigram — hybrid stem & no-stem |
| **Retrieval** | Cosine Similarity + BM25 Okapi |
| **Boosting** | Pilar keyword detection + Jaccard overlap |
| **Database** | SQLite (riwayat, feedback, analitik) |
| **UI** | Streamlit |

### 📊 Bobot Scoring
```
Score = 0.55 × TF-IDF_hybrid
      + 0.15 × BM25
      + 0.25 × Pilar_boost
      + 0.05 × Keyword_overlap
```

### 🎯 Threshold Confidence
| Label | Score |
|-------|-------|
| Tinggi | ≥ 0.18 |
| Sedang | ≥ 0.08 |
| Rendah | ≥ 0.04 |
| Tidak Relevan | < 0.04 |

### 📚 Dataset
- **1000 QnA** dari 5 pilar (200 tiap pilar)
- Pilar: Pancasila, UUD 1945, NKRI, Bhinneka Tunggal Ika, Integrasi 4 Pilar
    """)


# ══════════════════════════════════════════════════════════════════════════════
# ROUTER
# ══════════════════════════════════════════════════════════════════════════════

if   "Chat"     in page: render_chat_page()
elif "Analitik" in page: render_analytics_page()
elif "Riwayat"  in page: render_history_page()
elif "Feedback" in page: render_feedback_page()
elif "Tentang"  in page: render_about_page()
