"""
Dashboard Streamlit - Mesin Pencari Fashion (Wolipop)
Perbandingan BM25 vs Semantic Search vs Hybrid Search (RRF)  |  Tugas 3 Temu Kembali Informasi
Jalankan lokal:  streamlit run app.py
"""
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st

# =====================================================================
# KONFIGURASI (harus sama dengan notebook Tugas 3)
# =====================================================================
BASE = Path(__file__).resolve().parent
PATH_PRE = BASE / "data" / "dataset_preprocessed.csv"
PATH_RAW = [BASE / "data" / "dataset_crawling_ir.csv", BASE / "data" / "dataset_wolipop_fashion.csv",
            BASE / "dataset_wolipop_fashion.csv"]
PATH_EMB = BASE / "index" / "embeddings_chunks.npz"
DIR_EVAL = BASE / "evaluation"

MODEL_NAME = os.environ.get("MODEL_NAME", "intfloat/multilingual-e5-small")
USE_E5_PREFIX = "e5" in MODEL_NAME.lower()
PFX_P, PFX_Q = ("passage: ", "query: ") if USE_E5_PREFIX else ("", "")
CHUNK_WORDS, CHUNK_OVERLAP = 150, 30

METODE = ["BM25", "Semantic", "Hybrid RRF"]
METRIK = ["P@5", "R@5", "F1@5", "P@10", "R@10", "F1@10", "AP@10", "RR", "nDCG@10"]
CONTOH_QUERY = ["kebaya modern", "batik", "pakaian adat perempuan Indonesia",
                "alas kaki santai untuk sehari-hari", "perhiasan untuk leher dan telinga",
                "busana dari bahan bekas yang tidak merusak bumi"]

st.set_page_config(page_title="Mesin Pencari Fashion - Wolipop", page_icon="👗", layout="wide")


# =====================================================================
# CUSTOM DESIGN - FASHION EDITORIAL
# Hanya mengubah tampilan, tidak mengubah logika pencarian
# =====================================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
    --cream: #F5F1EB;
    --white: #FFFFFF;
    --dark: #29251F;
    --mocha: #B69B7D;
    --muted: #898176;
    --border: #E8E1D8;
}

.stApp {
    background: var(--cream);
    color: var(--dark);
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1450px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: var(--dark) !important;
    font-family: 'Playfair Display', serif !important;
}

h1 {
    font-size: 3rem !important;
    font-weight: 600 !important;
}

h2 {
    font-size: 2rem !important;
}

p, label, .stMarkdown {
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: #29251F;
}

[data-testid="stSidebar"] * {
    color: #F5F1EB !important;
}

[data-testid="stSidebar"] h1 {
    font-size: 1.7rem !important;
}

[data-testid="stSidebar"] [data-testid="stSlider"] {
    padding-bottom: 12px;
}

.stTextInput input {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
    min-height: 48px;
}

.stTextInput input:focus {
    border-color: var(--mocha);
    box-shadow: 0 0 0 2px rgba(182,155,125,.15);
}

.stButton button {
    border-radius: 10px;
    border: 1px solid var(--border);
    background: white;
    color: var(--dark);
    font-weight: 500;
    transition: all .2s ease;
}

.stButton button:hover {
    background: var(--dark);
    color: white;
    border-color: var(--dark);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: transparent;
    border-bottom: 1px solid var(--border);
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px 8px 0 0;
    padding: 12px 20px;
    color: var(--muted);
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: var(--dark) !important;
    border-bottom: 2px solid var(--mocha);
}

[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border: 1px solid var(--border);
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: var(--dark);
    font-weight: 700;
}

[data-testid="stMetricLabel"] {
    color: var(--muted);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 12px;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

.stSelectbox, .stMultiSelect {
    border-radius: 10px;
}

hr {
    border-color: var(--border);
}

.stAlert {
    border-radius: 12px;
}

[data-testid="stExpander"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================================
# PRAPEMROSESAN (sama dengan Tugas 2)
# =====================================================================
STOPWORDS_DOMAIN = {"wolipop", "detikcom", "detik", "jakarta", "foto", "video", "baca", "juga",
                    "simak", "kata", "ujar", "nya", "dok", "instagram", "via",
                    "jadi", "sebut", "lebih", "lihat", "orang", "buat", "sama", "satu", "baru",
                    "baik", "hari", "tahun", "aku", "diri", "salah", "banyak", "kali", "bisa",
                    "punya", "unggah", "caption"}
SLANG = {"yg": "yang", "dgn": "dengan", "utk": "untuk", "tdk": "tidak", "dr": "dari",
         "krn": "karena", "dg": "dengan", "sbg": "sebagai", "spt": "seperti"}


@st.cache_resource(show_spinner="Menyiapkan stemmer Sastrawi...")
def get_nlp():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    stemmer = StemmerFactory().create_stemmer()
    stop = set(StopWordRemoverFactory().get_stop_words()) | STOPWORDS_DOMAIN
    return stemmer, stop, {}


def normalize(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess(text):
    stemmer, stop, cache = get_nlp()
    toks = re.findall(r"[a-z]+", normalize(text))
    toks = [SLANG.get(t, t) for t in toks]
    toks = [t for t in toks if t not in stop and len(t) > 2]
    out = []
    for t in toks:
        if t not in cache:
            cache[t] = stemmer.stem(t)
        out.append(cache[t])
    return [t for t in out if t not in stop and len(t) > 2]


# =====================================================================
# DATA & INDEKS BM25
# =====================================================================
@st.cache_data(show_spinner="Memuat dataset...")
def load_corpus():
    if PATH_PRE.exists():
        df = pd.read_csv(PATH_PRE)
        src = "dataset_preprocessed.csv"
        df["tokens"] = df["tokens"].fillna("").astype(str).str.split()
    else:
        raw = next((p for p in PATH_RAW if p.exists()), None)
        if raw is None:
            return None, None
        df = pd.read_csv(raw)
        src = f"{raw.name} (diproses ulang)"
        df["title"] = df["title"].fillna("").astype(str).str.strip()
        df["content"] = df["content"].fillna("").astype(str).str.strip()
        df = df[(df["title"] != "") & (df["content"] != "")]
        df = df.drop_duplicates(subset="url").drop_duplicates(subset="content").reset_index(drop=True)
        df["tokens"] = (df["title"] + ". " + df["content"]).apply(preprocess)
        df = df[df["tokens"].apply(len) > 0].reset_index(drop=True)
    df["title"] = df["title"].fillna("").astype(str)
    df["content"] = df["content"].fillna("").astype(str)
    if "kategori" not in df.columns:
        df["kategori"] = "-"
    df["n_token"] = df["tokens"].apply(len)
    return df[["doc_id", "title", "url", "content", "kategori", "tokens", "n_token"]], src


@st.cache_resource(show_spinner="Membangun inverted index BM25...")
def build_index(src):
    df, _ = load_corpus()
    inv = defaultdict(dict)
    doc_len = {}
    for d, toks in zip(df["doc_id"], df["tokens"]):
        doc_len[d] = len(toks)
        for t, f in Counter(toks).items():
            inv[t][d] = f
    inv = dict(inv)
    doc_ids = list(df["doc_id"])
    return SimpleNamespace(
        inv=inv, doc_len=doc_len, DF={t: len(p) for t, p in inv.items()},
        N=len(doc_ids), avgdl=sum(doc_len.values()) / len(doc_ids), doc_ids=doc_ids,
        meta=df.set_index("doc_id")[["title", "url", "content", "kategori"]].to_dict("index"))


# =====================================================================
# SEMANTIC SEARCH (embedding chunk)
# =====================================================================
def make_chunks(title, content):
    words = content.split()
    step = CHUNK_WORDS - CHUNK_OVERLAP
    out = []
    for s in range(0, max(len(words), 1), step):
        piece = " ".join(words[s:s + CHUNK_WORDS])
        if piece:
            out.append(f"{title}. {piece}")
        if s + CHUNK_WORDS >= len(words):
            break
    return out or [title]


@st.cache_resource(show_spinner="Memuat model embedding (pertama kali bisa beberapa menit)...")
def load_model(name):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(name, device="cpu")
    if "e5" in name.lower():
        m.max_seq_length = 512
    return m


@st.cache_resource(show_spinner="Menyiapkan indeks vektor...")
def load_vectors(name, src):
    ix = build_index(src)
    texts, doc_idx = [], []
    pos = {d: i for i, d in enumerate(ix.doc_ids)}
    for d in ix.doc_ids:
        for c in make_chunks(ix.meta[d]["title"], ix.meta[d]["content"]):
            texts.append(c)
            doc_idx.append(pos[d])
    emb, asal = None, "dihitung saat start"
    if PATH_EMB.exists():
        z = np.load(PATH_EMB, allow_pickle=True)
        if str(z["model"]) == name and int(z["n"]) == len(texts) and int(z["cw"]) == CHUNK_WORDS:
            emb, asal = z["emb"], "cache embeddings_chunks.npz"
    if emb is None:
        model = load_model(name)
        emb = model.encode([PFX_P + t for t in texts], batch_size=32, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True)
        try:
            PATH_EMB.parent.mkdir(exist_ok=True)
            np.savez(PATH_EMB, emb=emb, model=name, n=len(texts), cw=CHUNK_WORDS)
        except Exception:
            pass
    return SimpleNamespace(emb=emb.astype("float32"), doc_idx=np.array(doc_idx), n_chunk=len(texts), asal=asal)


# =====================================================================
# MUAT SEMUA KOMPONEN
# =====================================================================
DF_DOCS, SRC = load_corpus()
if DF_DOCS is None:
    st.error("Dataset tidak ditemukan. Letakkan `data/dataset_preprocessed.csv` (atau "
             "`dataset_wolipop_fashion.csv`) di folder yang sama dengan app.py. Lihat README.md.")
    st.stop()
IDX = build_index(SRC)

# =====================================================================
# SIDEBAR
# =====================================================================
with st.sidebar:
    st.title("👗 Mesin Pencari Fashion")
    st.caption("Sumber: wolipop.detik.com · Tugas 3 Temu Kembali Informasi")
    use_sem = st.toggle("Aktifkan Semantic & Hybrid", value=True,
                        help="Matikan jika memori server terbatas; hanya BM25 yang dipakai.")
    st.subheader("Pengaturan")
    TOPK = st.slider("Top-k hasil", 3, 20, 10)
    RRF_K = st.slider("Konstanta k pada RRF", 1, 100, 60, help="RRF(d) = Σ 1 / (k + rank)")
    DEPTH = st.slider("Kedalaman peringkat untuk RRF", 20, 300, 100, 10)
    K1 = st.slider("BM25 k1", 0.5, 2.0, 1.2, 0.1)
    B = st.slider("BM25 b", 0.0, 1.0, 0.75, 0.05)

VEC, MODEL, SEM_ERR = None, None, None
if use_sem:
    try:
        MODEL = load_model(MODEL_NAME)
        VEC = load_vectors(MODEL_NAME, SRC)
    except Exception as e:                       # mis. memori habis / gagal unduh model
        SEM_ERR = f"{type(e).__name__}: {e}"
SEM_OK = VEC is not None

with st.sidebar:
    st.subheader("Status")
    st.write(f"📄 {IDX.N} dokumen · {len(IDX.inv)} term")
    if SEM_OK:
        st.write(f"🧠 `{MODEL_NAME}`")
        st.write(f"🔢 {VEC.n_chunk} chunk · dimensi {VEC.emb.shape[1]}")
        st.caption(f"Embedding: {VEC.asal}")
    elif use_sem:
        st.warning("Semantic tidak dapat dimuat, aplikasi memakai BM25 saja.")
        st.caption(SEM_ERR)


# =====================================================================
# FUNGSI PENCARIAN
# =====================================================================
def bm25_search(query, k=10, k1=None, b=None):
    k1 = K1 if k1 is None else k1
    b = B if b is None else b
    terms = [t for t in set(preprocess(query)) if t in IDX.DF]
    scores = defaultdict(float)
    for t in terms:
        df_t = IDX.DF[t]
        idf = math.log(1 + (IDX.N - df_t + 0.5) / (df_t + 0.5))
        for d, f in IDX.inv[t].items():
            scores[d] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * IDX.doc_len[d] / IDX.avgdl))
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]


def semantic_search(query, k=10):
    if not SEM_OK or not query.strip():
        return []
    qv = MODEL.encode([PFX_Q + query], normalize_embeddings=True, convert_to_numpy=True)[0].astype("float32")
    sims = VEC.emb @ qv
    best = np.full(IDX.N, -1.0, dtype="float32")
    np.maximum.at(best, VEC.doc_idx, sims)
    order = np.argsort(-best)[:k]
    return [(IDX.doc_ids[i], float(best[i])) for i in order]


def rrf_fuse(rank_lists, k_rrf=60, topk=10):
    skor = defaultdict(float)
    for lst in rank_lists:
        for r, (d, _) in enumerate(lst, 1):
            skor[d] += 1.0 / (k_rrf + r)
    return sorted(skor.items(), key=lambda x: x[1], reverse=True)[:topk]


def hybrid_search(query, k=10, k_rrf=None, depth=None):
    k_rrf = RRF_K if k_rrf is None else k_rrf
    depth = DEPTH if depth is None else depth
    return rrf_fuse([bm25_search(query, depth), semantic_search(query, depth)], k_rrf, k)


def run_method(nama, query, k):
    t0 = time.perf_counter()
    if nama == "BM25":
        res = bm25_search(query, k)
    elif nama == "Semantic":
        res = semantic_search(query, k)
    else:
        res = hybrid_search(query, k)
    return res, (time.perf_counter() - t0) * 1000


def rrf_detail(query, k):
    b = {d: r for r, (d, _) in enumerate(bm25_search(query, DEPTH), 1)}
    s = {d: r for r, (d, _) in enumerate(semantic_search(query, DEPTH), 1)}
    rows = []
    for d, sc in hybrid_search(query, k):
        rb, rs = b.get(d), s.get(d)
        rows.append({"doc_id": d, "judul": IDX.meta[d]["title"][:70], "rank BM25": rb, "rank Semantic": rs,
                     f"1/({RRF_K}+rank) BM25": round(1 / (RRF_K + rb), 5) if rb else 0.0,
                     f"1/({RRF_K}+rank) Sem": round(1 / (RRF_K + rs), 5) if rs else 0.0,
                     "RRF": round(sc, 5)})
    return pd.DataFrame(rows)


def esc(s):
    return s.replace("$", "\\$")


def make_snippet(doc_id, query, width=220):
    content = IDX.meta[doc_id]["content"]
    words = set(re.findall(r"[a-z]+", query.lower())) | set(preprocess(query))
    words = [w for w in words if len(w) > 2]
    m = re.search("|".join(re.escape(w) for w in words), content, flags=re.I) if words else None
    if m:
        start = max(0, m.start() - width // 3)
        return ("... " if start > 0 else "") + content[start:start + width] + " ..."
    return content[:width] + " ..."


# ---------- Metrik evaluasi (sama dengan notebook) ----------
def prf_k(ranked, rel, k):
    hit = len(set(ranked[:k]) & rel)
    p = hit / k
    r = hit / len(rel) if rel else float("nan")
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def ap_at_k(ranked, rel, k=10):
    hit, s = 0, 0.0
    for i, d in enumerate(ranked[:k], 1):
        if d in rel:
            hit += 1
            s += hit / i
    return s / min(len(rel), k) if rel else 0.0


def rr_at_k(ranked, rel, k=10):
    for i, d in enumerate(ranked[:k], 1):
        if d in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, rel, k=10):
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in rel)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def semua_metrik(ranked, rel):
    row = {}
    for k in (5, 10):
        p, r, f = prf_k(ranked, rel, k)
        row.update({f"P@{k}": p, f"R@{k}": r, f"F1@{k}": f})
    row["AP@10"], row["RR"], row["nDCG@10"] = ap_at_k(ranked, rel), rr_at_k(ranked, rel), ndcg_at_k(ranked, rel)
    return row


@st.cache_data
def load_gt():
    sets = {}
    for fn, nama in [("queries.csv", "A - leksikal"), ("queries_semantik.csv", "B - semantik")]:
        p = DIR_EVAL / fn
        if p.exists():
            g = pd.read_csv(p)
            sets[nama] = {r.query: (set(str(r.relevan).split()) if pd.notna(r.relevan) else set())
                          for r in g.itertuples()}
    return sets


GT_SETS = load_gt()
GT_FLAT = {q: (nama, rel) for nama, qs in GT_SETS.items() for q, rel in qs.items()}



def render_card(rank, d, score, query, rel=None):
    m = IDX.meta[d]

    tanda = "" if rel is None else (
        " ✅ Relevan" if d in rel else " ❌ Tidak relevan"
    )

    judul = m["title"].replace("[", "(").replace("]", ")")

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="display:flex; align-items:center;
                        justify-content:space-between;
                        margin-bottom:10px;">
                <span style="font-size:12px; letter-spacing:2px;
                             color:#A18B70; font-weight:700;">
                    RESULT {rank:02d}
                </span>
                <span style="font-size:12px; color:#898176;">
                    {m['kategori']}
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            esc(f"### [{judul}]({m['url']})")
        )

        st.caption(
            f"{d}  ·  Score {score:.4f}  ·  {tanda}"
        )

        st.markdown(
            esc(make_snippet(d, query))
        )


# =====================================================================
# HALAMAN
# =====================================================================
tab_cari, tab_eval, tab_data, tab_info = st.tabs(["🔎 Pencarian", "📊 Evaluasi", "📚 Dataset", "ℹ️ Tentang"])

# ------------------------------- PENCARIAN -------------------------------
with tab_cari:
    st.session_state.setdefault("q", CONTOH_QUERY[0])
    st.text_input("Ketik query pencarian", key="q", placeholder="contoh: kebaya modern")
    st.caption("Contoh query (klik untuk mencoba):")
    cols = st.columns(len(CONTOH_QUERY))
    for c, ex in zip(cols, CONTOH_QUERY):
        c.button(ex, key=f"ex_{ex}", width="stretch", on_click=lambda e=ex: st.session_state.update(q=e))

    opsi = METODE + ["Bandingkan ketiganya"]
    if not SEM_OK:
        opsi = ["BM25"]
    mode = st.radio("Metode", opsi, horizontal=True)
    query = st.session_state.q.strip()

    if not query:
        st.info("Masukkan query untuk mulai mencari.")
    elif not preprocess(query) and not SEM_OK:
        st.warning("Query hanya berisi stopword/simbol setelah prapemrosesan. Coba kata kunci lain.")
    else:
        info = GT_FLAT.get(query)
        rel = info[1] if info else None
        st.write(f"**Token BM25 (setelah stemming & stopword):** `{preprocess(query)}`")
        if info:
            st.success(f"Query ini ada di ground truth set **{info[0]}** ({len(rel)} dokumen relevan). "
                       "✅ = relevan, ❌ = tidak relevan menurut ground truth.")

        if mode != "Bandingkan ketiganya":
            res, ms = run_method(mode, query, TOPK)
            m1, m2, m3 = st.columns(3)
            m1.metric("Waktu query", f"{ms:.1f} ms")
            m2.metric("Dokumen ditemukan", len(res))
            if rel is not None and res:
                m3.metric("AP@10", f"{ap_at_k([d for d, _ in res], rel):.3f}")
            if not res:
                st.warning("Tidak ada dokumen yang cocok (term query tidak ada di index BM25).")
            for r, (d, s) in enumerate(res, 1):
                render_card(r, d, s, query, rel)
            if mode == "Hybrid RRF" and res:
                with st.expander("Lihat perhitungan RRF"):
                    st.dataframe(rrf_detail(query, min(TOPK, 10)), width="stretch", hide_index=True)
        else:
            kk = max(TOPK, 10)
            hasil, waktu = {}, {}
            for nama in METODE:
                hasil[nama], waktu[nama] = run_method(nama, query, kk)
            cols = st.columns(3)
            for c, nama in zip(cols, METODE):
                with c:
                    st.subheader(nama)
                    ranked = [d for d, _ in hasil[nama]]
                    teks = f"{waktu[nama]:.1f} ms"
                    if rel is not None:
                        teks += f" · P@10 {prf_k(ranked, rel, 10)[0]:.2f} · AP@10 {ap_at_k(ranked, rel):.2f}"
                    st.caption(teks)
                    for r, (d, s) in enumerate(hasil[nama][:TOPK], 1):
                        tanda = "" if rel is None else (" ✅" if d in rel else " ❌")
                        judul = IDX.meta[d]["title"].replace("[", "(").replace("]", ")")
                        st.markdown(esc(f"**{r}.** [{judul}]({IDX.meta[d]['url']}){tanda}  \n`{d}` · skor {s:.4f}"))
            b_set = {d for d, _ in hasil["BM25"][:TOPK]}
            s_set = {d for d, _ in hasil["Semantic"][:TOPK]}
            h_set = {d for d, _ in hasil["Hybrid RRF"][:TOPK]}
            uni = b_set | s_set
            st.divider()
            o1, o2, o3 = st.columns(3)
            o1.metric("Irisan BM25 ∩ Semantic", len(b_set & s_set))
            o2.metric("Jaccard BM25 vs Semantic", f"{len(b_set & s_set) / len(uni):.2f}" if uni else "-")
            o3.metric("Hybrid berisi dokumen dari kedua metode", len(h_set & b_set & s_set))
            hanya_s = s_set - b_set
            if hanya_s:
                st.write("**Hanya ditemukan Semantic (tidak ada di Top-k BM25):** " +
                         ", ".join(f"`{d}`" for d in sorted(hanya_s)))
            with st.expander("Lihat perhitungan RRF"):
                st.dataframe(rrf_detail(query, min(TOPK, 10)), width="stretch", hide_index=True)

# ------------------------------- EVALUASI -------------------------------
with tab_eval:
    st.subheader("Hasil evaluasi dari notebook")
    f_mean, f_pq, f_sens = (DIR_EVAL / "hasil_tugas3_rata2.csv", DIR_EVAL / "hasil_tugas3_per_query.csv",
                            DIR_EVAL / "hasil_tugas3_sensitivitas_rrf.csv")
    if f_mean.exists():
        mean_all = pd.read_csv(f_mean)
        for nama_set in mean_all["set"].unique():
            sub = mean_all[mean_all["set"] == nama_set].set_index("metode").drop(columns="set")
            st.markdown(f"**Set {nama_set}** - rata-rata per metode")
            st.dataframe(sub.round(3), width="stretch")
            st.bar_chart(sub[[c for c in METRIK if c in sub.columns]].T)
    else:
        st.info("`evaluation/hasil_tugas3_rata2.csv` belum ada. Jalankan notebook Tugas 3 lalu salin folder `evaluation/`.")

    if f_pq.exists():
        pq = pd.read_csv(f_pq)
        c1, c2 = st.columns(2)
        s_pick = c1.selectbox("Set query", pq["set"].unique())
        m_pick = c2.selectbox("Metrik per query", [m for m in METRIK if m in pq.columns], index=METRIK.index("AP@10"))
        pv = pq[pq["set"] == s_pick].pivot(index="query", columns="metode", values=m_pick)
        pv = pv[[m for m in METODE if m in pv.columns]]
        st.dataframe(pv.round(3), width="stretch")
        if {"Hybrid RRF", "BM25"} <= set(pv.columns):
            d = pv["Hybrid RRF"] - pv["BM25"]
            st.caption(f"Hybrid vs BM25 pada {m_pick}: {int((d > 1e-9).sum())} menang / "
                       f"{int((d.abs() <= 1e-9).sum())} seri / {int((d < -1e-9).sum())} kalah")

    if f_sens.exists():
        st.markdown("**Sensitivitas parameter k pada RRF**")
        sens = pd.read_csv(f_sens)
        st.dataframe(sens.round(3), width="stretch", hide_index=True)
        st.line_chart(sens.set_index("k RRF"))

    st.divider()
    st.subheader("Hitung ulang evaluasi (memakai pengaturan di sidebar)")
    if not GT_SETS:
        st.info("File ground truth (`evaluation/queries.csv`, `queries_semantik.csv`) tidak ditemukan.")
    elif not SEM_OK:
        st.info("Aktifkan Semantic di sidebar untuk membandingkan ketiga metode.")
    else:
        pilih = st.selectbox("Set query", list(GT_SETS), key="set_live")
        if st.button("Hitung ulang", type="primary"):
            with st.spinner("Menghitung..."):
                baris = []
                for q, rel_q in GT_SETS[pilih].items():
                    b, s = bm25_search(q, DEPTH), semantic_search(q, DEPTH)
                    kandidat = {"BM25": b[:10], "Semantic": s[:10], "Hybrid RRF": rrf_fuse([b, s], RRF_K, 10)}
                    for nama, lst in kandidat.items():
                        baris.append({"query": q, "metode": nama, **semua_metrik([d for d, _ in lst], rel_q)})
                live = pd.DataFrame(baris)
            st.caption(f"Parameter: k1={K1}, b={B}, k RRF={RRF_K}, depth={DEPTH}")
            rata = live.groupby("metode")[METRIK].mean().loc[METODE]
            st.dataframe(rata.round(3), width="stretch")
            st.bar_chart(rata.T)
            with st.expander("Hasil per query (AP@10)"):
                st.dataframe(live.pivot(index="query", columns="metode", values="AP@10")[METODE].round(3),
                             width="stretch")
        st.caption("Catatan: ground truth dibuat otomatis dari kecocokan kata kunci, sehingga cenderung "
                   "menguntungkan BM25 (set A). Set B memakai query berbasis makna.")


with tab_cari:

    st.markdown("""
    <div style="padding: 15px 0 25px 0;">
        <div style="font-size:12px; letter-spacing:4px;
                    color:#A18B70; font-weight:600;">
            THE FASHION DISCOVERY
        </div>
        <h1 style="font-family:'Playfair Display',serif;
                   font-size:46px; margin:8px 0;">
            Find Your Style.
        </h1>
        <p style="color:#898176; font-size:15px;">
            Discover fashion inspiration through intelligent search.
            Explore trends, culture, and timeless style.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.session_state.setdefault("q", CONTOH_QUERY[0])

    # Lanjutkan kode pencarian lama di bawah sini
        

# ------------------------------- DATASET -------------------------------
with tab_data:
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Jumlah dokumen", IDX.N)
    d2.metric("Ukuran vocabulary", len(IDX.inv))
    d3.metric("Rata-rata token/dokumen", f"{IDX.avgdl:.0f}")
    d4.metric("Jumlah kategori", DF_DOCS["kategori"].nunique())

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Dokumen per kategori**")
        st.bar_chart(DF_DOCS["kategori"].value_counts())
    with g2:
        st.markdown("**Sebaran panjang dokumen (token)**")
        hist, edges = np.histogram(DF_DOCS["n_token"], bins=15)
        st.bar_chart(pd.DataFrame({"jumlah dokumen": hist}, index=[f"{int(e)}" for e in edges[:-1]]))

    f1, f2 = st.columns([1, 2])
    kat = f1.multiselect("Kategori", sorted(DF_DOCS["kategori"].unique()))
    cari_judul = f2.text_input("Cari di judul")
    view = DF_DOCS
    if kat:
        view = view[view["kategori"].isin(kat)]
    if cari_judul:
        view = view[view["title"].str.contains(cari_judul, case=False, na=False)]
    st.dataframe(view[["doc_id", "title", "kategori", "n_token", "url"]], width="stretch", hide_index=True,
                 column_config={"url": st.column_config.LinkColumn("url")})

    st.markdown("**Lihat satu dokumen**")
    pick = st.selectbox("doc_id", DF_DOCS["doc_id"], key="doc_pick")
    row = DF_DOCS[DF_DOCS["doc_id"] == pick].iloc[0]
    st.markdown(esc(f"### [{row['title']}]({row['url']})"))
    st.caption(f"{row['kategori']} · {row['n_token']} token")
    cA, cB = st.columns([2, 1])
    with cA:
        st.markdown(esc(row["content"][:1500] + (" ..." if len(row["content"]) > 1500 else "")))
    with cB:
        top = Counter(row["tokens"]).most_common(15)
        st.dataframe(pd.DataFrame(top, columns=["token", "n"]), hide_index=True, width="stretch")

# ------------------------------- TENTANG -------------------------------
with tab_info:
    st.markdown(r"""
### Alur sistem
**Koleksi (hasil crawling Wolipop)** → **Prapemrosesan** (case folding, normalisasi, tokenisasi, stopword, stemming Sastrawi)
→ **Indeks**: inverted index (BM25) dan embedding chunk (Semantic) → **Query** → **Retrieval & ranking** → **Top-k**

| Metode | Cara kerja | Parameter di sidebar |
|---|---|---|
| **BM25** | Skor berbasis TF, IDF, dan normalisasi panjang dokumen pada term hasil stemming | k1, b |
| **Semantic** | Query dan dokumen diubah menjadi vektor (model multibahasa); skor = cosine similarity, skor dokumen = chunk terbaik | model embedding (lihat sidebar) |
| **Hybrid RRF** | Menggabungkan **peringkat** BM25 dan Semantic | k RRF, kedalaman peringkat |

**BM25:** $\mathrm{score}(q,d)=\sum_{t\in q}\mathrm{IDF}(t)\,\dfrac{f_{t,d}(k_1+1)}{f_{t,d}+k_1\left(1-b+b\frac{|d|}{\mathrm{avgdl}}\right)}$

**RRF:** $\mathrm{RRF}(d)=\sum_{m}\dfrac{1}{k+\mathrm{rank}_m(d)}$. RRF memakai peringkat, bukan skor, sehingga skala BM25 dan cosine tidak perlu disamakan.

### Cara membaca hasil
- Query yang ada di ground truth otomatis diberi tanda ✅/❌ dan metrik (P@10, AP@10).
- Mode **Bandingkan ketiganya** menunjukkan dokumen yang hanya ditemukan Semantic, yaitu kasus ketika BM25 terkendala perbedaan kosakata.

### Keterbatasan
- Ground truth dibuat otomatis dari kecocokan kata kunci pada teks mentah, jadi tidak sepenuhnya objektif.
- Koleksi kecil (± ratusan dokumen) dan jumlah query evaluasi sedikit.
- Hasil Semantic bergantung pada model embedding, ukuran chunk, dan max-pooling.
""")
