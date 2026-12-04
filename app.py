import os
os.environ["NUMBA_DISABLE_JIT"] = "1"
# =========================================================
# IMPORT LIBRARY
# =========================================================

import html
import json
import io
import torch
import joblib
import numpy as np
import streamlit as st

from pathlib import Path
from unittest.mock import patch

    # -----------------------------------------------------
# DEBUG UMAP AND NUMBA
# -----------------------------------------------------

import numba
import llvmlite
import sklearn
import umap

# =========================================================
# 1. KONFIGURASI DIREKTORI MODEL
# =========================================================

ROOT = Path(__file__).resolve().parent

config = json.loads(
    (ROOT / "model_paths.json").read_text(
        encoding="utf-8"
    )
)

MODELS = (ROOT / config["models_dir"]).resolve()

SETFIT_PATH = (ROOT / config["setfit_path"]).resolve()

BERTOPIC_PATH = (ROOT / config["bertopic_path"]).resolve()


# =========================================================
# 2. KONFIGURASI WEBSITE
# =========================================================

st.set_page_config(
    page_title="PLN Mobile Sentiment & Topic Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.html("""
<style>

.stApp {
    background: #FFFFFF;
    color: #101C30;
}

.block-container {
    max-width: 1600px;
    padding: 0.65rem 1rem 0.8rem;
}

header[data-testid="stHeader"] {
    display: none;
}

[data-testid="stVerticalBlock"] {
    gap: 0.55rem;
}

[data-testid="stHorizontalBlock"] {
    gap: 1rem;
}

/* HEADER */

.hero {
    display: flex;
    align-items: center;
    gap: 24px;
    background: linear-gradient(
        110deg,
        #06386C,
        #075B91 75%,
        #008DA6
    );
    color: white;
    padding: 22px 30px;
    border-radius: 18px;
    margin-bottom: 8px;
    min-height: 112px;
}

.brand {
    font-size: 32px;
    font-weight: 850;
    white-space: nowrap;
    border-right: 1px solid #C4E0F5;
    padding-right: 25px;
}

.brand span {
    background: #FFE000;
    color: #D33A21;
    padding: 5px 8px;
    border-radius: 5px;
    margin-right: 10px;
}

.hero-title {
    font-size: clamp(23px, 3vw, 40px);
    font-weight: 850;
    line-height: 1.13;
}

.hero-sub {
    font-size: clamp(13px, 1.6vw, 21px);
    margin-top: 8px;
    color: #E7F4FF;
}

/* PANEL */

[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stVerticalBlock"][style*="border"] {
    background: #F6F8FC;
    border-radius: 15px;
}

.panel-title {
    font-size: 24px;
    font-weight: 800;
    margin: 3px 0 8px;
    color: #101C30;
}

.panel-title span {
    color: #008ABD;
    margin-right: 8px;
}

/* RADIO BUTTON */

[data-testid="stRadio"] div[role="radiogroup"] {
    gap: 8px;
}

[data-testid="stRadio"] label {
    border: 1px solid #CBD7E6;
    border-radius: 11px;
    padding: 12px 10px;
    width: 100%;
    align-items: center;
    background: #FFFFFF;
}

[data-testid="stRadio"] label:has(input:checked) {
    border: 2px solid #0754DC;
    background: #E2EDFF;
}

[data-testid="stRadio"] label p {
    font-size: 15px;
    line-height: 1.4;
    font-weight: 650;
    color: #101C30;
}

[data-testid="stWidgetLabel"] p {
    font-size: 15px;
    font-weight: 700;
    color: #101C30;
}

/* TEXT AREA */

[data-testid="stTextArea"] textarea {
    background: white;
    color: #101C30;
    border: 1px solid #B9C8DB;
    border-radius: 10px;
    font-size: 15px;
    line-height: 1.5;
}

/* BUTTON */

.stButton button {
    border-radius: 9px;
    min-height: 43px;
    font-weight: 700;
}

.stButton button[kind="primary"] {
    background: #0754CC;
    border: 0;
    color: white;
}

.stButton button[kind="primary"]:hover {
    background: #063C98;
    color: white;
}

/* ACTIVE MODE */

.modebar {
    background: #E5EFFC;
    border-radius: 9px;
    padding: 9px 12px;
    font-weight: 700;
    font-size: 15px;
    margin-bottom: 5px;
    color: #101C30;
}

.modebar b {
    display: inline-block;
    background: #0754CC;
    color: white;
    border-radius: 7px;
    padding: 6px 12px;
    margin-left: 8px;
}

/* RESULT CARDS */

.result {
    border: 1px solid #D9E5EF;
    border-radius: 12px;
    padding: 16px;
    min-height: 220px;
    color: #101C30;
}

.result h3 {
    font-size: 17px;
    margin: 0 0 14px;
    padding: 0;
    color: #14243A;
}

.result h2 {
    margin: 0;
    padding: 0;
    font-size: 32px;
    color: #101C30;
    overflow-wrap: anywhere;
}

.result p {
    margin: 10px 0 5px;
    font-size: 15px;
}

/* KEYWORDS */

.chip {
    display: inline-block;
    background: #D5EAFF;
    color: #0754A0;
    border-radius: 18px;
    padding: 6px 12px;
    margin: 4px 3px;
    font-size: 14px;
    font-weight: 650;
}

/* PROGRESS BAR */

.bar-bg {
    background: #E4E9EF;
    border-radius: 5px;
    height: 16px;
    overflow: hidden;
}

.bar-fill {
    height: 100%;
    border-radius: 5px;
}

.bar-row {
    display: grid;
    grid-template-columns: 70px 1fr 68px;
    gap: 12px;
    align-items: center;
    margin: 10px 0;
    font-size: 15px;
}

.bar-row > span:last-child {
    text-align: right;
}

.prob-panel {
    border: 1px solid #DBE3EF;
    border-radius: 12px;
    padding: 13px 16px;
    background: white;
    color: #101C30;
}

/* SUMMARY */

.summary {
    background: #EFEDFC;
    border-radius: 12px;
    padding: 14px 16px;
    line-height: 1.5;
    color: #101C30;
}

/* EMPTY STATE */

.empty {
    color: #67778D;
    padding: 80px 10px;
    text-align: center;
    border: 1px dashed #C5D3E5;
    border-radius: 12px;
    background: #FFFFFF;
}

/* MODEL STATUS */

.model-status {
    background: #EAF8EF;
    color: #16743B;
    padding: 10px 12px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
}

.model-unavailable {
    background: #FFF5DD;
    color: #936300;
    padding: 10px 12px;
    border-radius: 8px;
    font-size: 13px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #475569;
    font-size: 14px;
    margin-top: 12px;
    border-top: 1px solid #D1DBE7;
    padding-top: 12px;
}

hr {
    margin: 0.55rem 0 !important;
}

@media(max-width:700px) {

    .brand {
        display: none;
    }

    .hero {
        padding: 18px;
    }

    .result {
        min-height: 160px;
    }
}

</style>
""")


# =========================================================
# 4. KONFIGURASI SENTIMEN DAN MODE
# =========================================================

COLORS = {
    "Positif": "#05963B",
    "Netral": "#D6A000",
    "Negatif": "#DC2626"
}

LABELS = [
    "Positif",
    "Netral",
    "Negatif"
]

MODE1 = "Mode 1 — SetFit + BERTopic"

MODE2 = "Mode 2 — TF-IDF + SVM + LDA"

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =========================================================
# 5. TEXT PREPROCESSING
# =========================================================

def preprocess_setfit(text):

    # Sesuaikan dengan preprocessing saat training.
    return text.strip()


def preprocess_bertopic(text):

    # Sesuaikan dengan preprocessing saat training.
    return text.strip()


def preprocess_baseline(text):

    # Sesuaikan dengan preprocessing saat training.
    return text.strip()


# =========================================================
# 6. PEMERIKSAAN KETERSEDIAAN MODEL
# =========================================================

def check_models(mode):

    if mode == MODE1:

        required = [
            SETFIT_PATH / "model.safetensors",
            SETFIT_PATH / "model_head.pkl",
            SETFIT_PATH / "modules.json",
            SETFIT_PATH / "config_setfit.json",
            SETFIT_PATH / "1_Pooling/config.json",
            BERTOPIC_PATH
        ]

    else:

        required = [
            MODELS / "svm_pipeline.joblib",
            MODELS / "lda_vectorizer.joblib",
            MODELS / "lda.joblib"
        ]

    missing = [
        str(path)
        for path in required
        if not path.exists()
    ]

    return len(missing) == 0, missing


# =========================================================
# 7. FIX SCIKIT-LEARN COMPATIBILITY
# =========================================================

def fix_setfit_head(model):

    head = model.model_head

    # Memperbaiki atribut multi_class yang tidak tersedia
    # akibat perbedaan versi scikit-learn.

    if type(head).__name__ == "LogisticRegression":

        if not hasattr(head, "multi_class"):

            head.multi_class = "auto"

    return model


# =========================================================
# 8. CUDA TO CPU COMPATIBILITY
# =========================================================

def load_tensor(data):

    return torch.load(
        io.BytesIO(data),
        map_location=DEVICE,
        weights_only=False
    )


# =========================================================
# 9. LOAD TRAINED MODELS
# =========================================================


# =========================================================
# BERTOPIC EMBEDDING COMPATIBILITY FIX
# =========================================================

import inspect

def fix_bertopic_embedding(topic_model, device):

    backend = getattr(
        topic_model, "embedding_model", None
    )

    embedding_model = getattr(
        backend, "embedding_model", None
    )

    if embedding_model is None:
        raise RuntimeError(
            "Embedding model BERTopic tidak ditemukan."
        )

    if hasattr(embedding_model, "to"):
        embedding_model.to(device)

    if hasattr(embedding_model, "eval"):
        embedding_model.eval()

    if not hasattr(embedding_model, "modules"):
        raise TypeError("Embedding backend tidak sesuai.")

    for module in embedding_model.modules():

        if not hasattr(module, "model_forward_params"):
            continue

        if module.model_forward_params is not None:
            continue

        inner_model = getattr(module, "model", None)

        if inner_model is None:
            inner_model = getattr(
                module, "auto_model", None
            )

        if inner_model is None:
            continue

        signature = inspect.signature(
            inner_model.forward
        )

        forward_params = {
            name
            for name, param in signature.parameters.items()
            if param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY
            )
        }

        if not forward_params:
            raise RuntimeError(
                "Parameter forward tidak ditemukan."
            )

        module.model_forward_params = forward_params

    return topic_model


@st.cache_resource
def load_models(mode):

    available, missing = check_models(mode)

    if not available:

        raise FileNotFoundError(
            "Model belum lengkap:\n"
            + "\n".join(missing)
        )

    # -----------------------------------------------------
    # MODE 1 — SETFIT + BERTOPIC
    # -----------------------------------------------------

    if mode == MODE1:

        from setfit import SetFitModel
        from bertopic import BERTopic

        # Load SetFit

        setfit_model = SetFitModel.from_pretrained(
            str(SETFIT_PATH),
            device=DEVICE
        )

        # FIX LOGISTIC REGRESSION

        setfit_model = fix_setfit_head(
            setfit_model
        )

        # FIX CUDA / CPU

        with patch(
            "torch.storage._load_from_bytes",
            side_effect=load_tensor
        ):

            bertopic_model = BERTopic.load(
                str(BERTOPIC_PATH)
            )

        # Pindahkan embedding model ke device aktif

        backend = getattr(
            bertopic_model,
            "embedding_model",
            None
        )

        embedding_model = getattr(
            backend,
            "embedding_model",
            None
        )

        if hasattr(embedding_model, "to"):

            embedding_model.to(DEVICE)

        bertopic_model = fix_bertopic_embedding(
            bertopic_model,
            DEVICE
        )

        return (
            setfit_model,
            bertopic_model
        )

    # -----------------------------------------------------
    # MODE 2 — TF-IDF + SVM + LDA
    # -----------------------------------------------------

    else:

        svm_model = joblib.load(
            MODELS / "svm_pipeline.joblib"
        )

        lda_vectorizer = joblib.load(
            MODELS / "lda_vectorizer.joblib"
        )

        lda_model = joblib.load(
            MODELS / "lda.joblib"
        )

        return (
            svm_model,
            lda_vectorizer,
            lda_model
        )


# =========================================================
# 10. KONVERSI OUTPUT MODEL
# =========================================================

def to_numpy(value):

    if hasattr(value, "detach"):

        value = value.detach().cpu().numpy()

    return np.asarray(value)


def scalar(value):

    return to_numpy(value).reshape(-1)[0].item()


# =========================================================
# 11. NORMALISASI LABEL
# =========================================================

def normalize_label(value, mode):

    value = str(value).strip()

    if mode == MODE1:

        config_path = (
            SETFIT_PATH / "config_setfit.json"
        )

        label_config = json.loads(
            config_path.read_text(
                encoding="utf-8"
            )
        )

        model_labels = label_config.get(
            "labels",
            []
        )

        if value.isdigit():

            idx = int(value)

            if 0 <= idx < len(model_labels):

                value = model_labels[idx]

    else:

        mapping_path = (
            MODELS / "label_mapping.json"
        )

        if mapping_path.exists():

            mapping = json.loads(
                mapping_path.read_text(
                    encoding="utf-8"
                )
            )

            value = mapping.get(
                "svm",
                {}
            ).get(value, value)

    value = str(value).strip().capitalize()

    if value not in LABELS:

        raise ValueError(
            f"Label model tidak dikenal: {value}"
        )

    return value


# =========================================================
# 12. PROBABILITAS SENTIMEN
# =========================================================

def probability_dict(classes, scores, mode):

    scores = to_numpy(scores).reshape(-1)

    if len(classes) != len(scores):

        raise ValueError(
            "Jumlah kelas dan probabilitas tidak sesuai."
        )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Probabilitas model tidak valid."
        )

    if np.any(scores < 0):

        raise ValueError(
            "Probabilitas model bernilai negatif."
        )

    if not np.isclose(scores.sum(), 1.0):

        raise ValueError(
            "Total probabilitas tidak sama dengan 1."
        )

    result = {}

    for cls, score in zip(classes, scores):

        label = normalize_label(
            cls,
            mode
        )

        result[label] = float(score)

    if set(result) != set(LABELS):

        raise ValueError(
            "Model harus memiliki tiga kelas sentimen."
        )

    return result


# =========================================================
# 13. NAMA TOPIK
# =========================================================

def topic_name(mode, topic_id, words):

    if topic_id == -1:

        if mode == MODE1:

            return "Topik belum teridentifikasi"

        return "Tidak ada kata dalam kosakata LDA"

    topic_mapping = MODELS / "topic_names.json"

    if topic_mapping.exists():

        data = json.loads(
            topic_mapping.read_text(
                encoding="utf-8"
            )
        )

        key = (
            "bertopic"
            if mode == MODE1
            else "lda"
        )

        mapped_name = data.get(
            key,
            {}
        ).get(str(topic_id))

        if mapped_name:

            return str(mapped_name)

    keywords = ", ".join(words[:3])

    if keywords:

        return (
            f"Topik {topic_id}: "
            f"{keywords.title()}"
        )

    return f"Topik {topic_id}"


# =========================================================
# 14. INFERENSI MODE 1
# =========================================================

def inference_mode1(text):

    sentiment_text = preprocess_setfit(text)

    topic_text = preprocess_bertopic(text)

    if not sentiment_text or not topic_text:

        raise ValueError(
            "Teks kosong setelah preprocessing."
        )

    setfit_model, bertopic_model = load_models(
        MODE1
    )

    # -----------------------------------------------------
    # SENTIMENT CLASSIFICATION
    # -----------------------------------------------------

    prediction = setfit_model.predict(
        [sentiment_text]
    )

    label = normalize_label(
        scalar(prediction),
        MODE1
    )

    # Probabilitas asli SetFit

    scores = setfit_model.predict_proba(
        [sentiment_text]
    )

    classes = getattr(
        setfit_model.model_head,
        "classes_",
        None
    )

    if classes is None:

        probabilities = None

    else:

        probabilities = probability_dict(
            classes,
            scores,
            MODE1
        )


    st.write("### Debug Model BERTopic")

    st.write("Numba:", numba.__version__)
    st.write("llvmlite:", llvmlite.__version__)
    st.write("UMAP:", umap.__version__)
    st.write("Scikit-learn:", sklearn.__version__)

    st.write(
        "UMAP metric:",
        repr(bertopic_model.umap_model.metric)
    )

    st.write(
        "Metric type:",
        type(bertopic_model.umap_model.metric).__name__
    )
    # -----------------------------------------------------
    # TOPIC MODELING
    # -----------------------------------------------------
    umap_model = bertopic_model.umap_model

    st.write("UMAP metric:", repr(umap_model.metric))
    st.write("UMAP metric type:", str(type(umap_model.metric)))

    distance_func = getattr(
        umap_model,
        "_input_distance_func",
        None
    )

    st.write("Input distance function:", repr(distance_func))
    st.write("Input distance function type:", str(type(distance_func)))

    st.write(
        "UMAP output metric:",
        repr(getattr(umap_model, "output_metric", None))
    )
    topics, _ = bertopic_model.transform(
        [topic_text]
    )

    topic_id = int(topics[0])

    words = []

    if topic_id != -1:

        topic_words = (
            bertopic_model.get_topic(topic_id)
            or []
        )

        words = [
            str(word)
            for word, weight in topic_words[:5]
        ]

    return {
        "label": label,
        "probabilities": probabilities,
        "topic_id": topic_id,
        "topic": topic_name(
            MODE1,
            topic_id,
            words
        ),
        "words": words,
        "mode": MODE1
    }


# =========================================================
# 15. INFERENSI MODE 2
# =========================================================

def inference_mode2(text):

    text = preprocess_baseline(text)

    if not text:

        raise ValueError(
            "Teks kosong setelah preprocessing."
        )

    svm, vectorizer, lda = load_models(
        MODE2
    )

    # -----------------------------------------------------
    # SENTIMENT CLASSIFICATION — SVM
    # -----------------------------------------------------

    prediction = svm.predict([text])

    label = normalize_label(
        scalar(prediction),
        MODE2
    )

    probabilities = None

    if hasattr(svm, "predict_proba"):

        scores = svm.predict_proba([text])

        probabilities = probability_dict(
            svm.classes_,
            scores,
            MODE2
        )

    # -----------------------------------------------------
    # TOPIC MODELING — LDA
    # -----------------------------------------------------

    x = vectorizer.transform([text])

    if x.nnz == 0:

        topic_id = -1
        words = []

    else:

        distribution = lda.transform(x)[0]

        topic_id = int(
            np.argmax(distribution)
        )

        vocab = (
            vectorizer.get_feature_names_out()
        )

        indices = np.argsort(
            lda.components_[topic_id]
        )[-5:][::-1]

        words = [
            str(vocab[i])
            for i in indices
        ]

    return {
        "label": label,
        "probabilities": probabilities,
        "topic_id": topic_id,
        "topic": topic_name(
            MODE2,
            topic_id,
            words
        ),
        "words": words,
        "mode": MODE2
    }


# =========================================================
# 16. FUNGSI ANALISIS UTAMA
# =========================================================

def infer(text, mode):

    if not text.strip():

        raise ValueError(
            "Masukkan ulasan terlebih dahulu."
        )

    if mode == MODE1:

        return inference_mode1(text)

    return inference_mode2(text)


# =========================================================
# 17. SESSION STATE
# =========================================================

def reset():

    st.session_state.review = ""

    st.session_state.result = None


def invalidate():

    st.session_state.result = None


if "review" not in st.session_state:

    st.session_state.review = ""


if "result" not in st.session_state:

    st.session_state.result = None


# =========================================================
# 18. HEADER WEBSITE
# =========================================================

st.html("""
<div class="hero">

    <div class="brand">

        <span>ϟ</span>PLN

    </div>

    <div>

        <div class="hero-title">

            PLN Mobile Sentiment &amp; Topic Analytics

        </div>

        <div class="hero-sub">

            Analisis Sentimen dan Pemodelan Topik
            Ulasan Aplikasi PLN Mobile

        </div>

    </div>

</div>
""")


# =========================================================
# 19. LAYOUT DASHBOARD
# =========================================================

left, right = st.columns(
    [1, 2.12],
    gap="small"
)


# =========================================================
# 20. PANEL KIRI — PENGATURAN ANALISIS
# =========================================================

with left:

    with st.container(border=True):

        st.html("""
        <div class="panel-title">

            <span>⚙</span>

            Pengaturan Analisis

        </div>
        """)

        descriptions = {

            MODE1:
                "Metode utama: klasifikasi sentimen "
                "SetFit dan pemodelan topik BERTopic",

            MODE2:
                "Baseline: klasifikasi sentimen "
                "TF-IDF + SVM dan pemodelan topik LDA"

        }

        mode = st.radio(
            "Pilih Mode Analisis",
            [MODE1, MODE2],
            format_func=lambda m: (
                m + "  \n" + descriptions[m]
            ),
            key="mode",
            on_change=invalidate
        )

        available, missing = check_models(mode)

        if available:

            st.html("""
            <div class="model-status">

                ● File model tersedia

            </div>
            """)

        else:

            st.html("""
            <div class="model-unavailable">

                Model belum tersedia atau belum lengkap.

            </div>
            """)

            with st.expander("Detail file model"):

                for path in missing:

                    st.text(Path(path).name)

        st.html("<hr>")

        # -------------------------------------------------
        # INPUT ULASAN
        # -------------------------------------------------

        st.html("""
        <div class="panel-title">

            <span>▤</span>

            Input Ulasan Pengguna

        </div>
        """)

        review = st.text_area(
            "Masukkan ulasan aplikasi PLN Mobile",
            height=170,
            key="review",
            on_change=invalidate,
            label_visibility="collapsed",
            placeholder=(
                "Masukkan ulasan pengguna "
                "aplikasi PLN Mobile di sini..."
            )
        )

        button1, button2 = st.columns(
            [1.7, 1],
            gap="small"
        )

        with button1:

            run = st.button(
                "Analisis Ulasan",
                type="primary",
                use_container_width=True,
                disabled=not available
            )

        with button2:

            st.button(
                "Reset",
                use_container_width=True,
                on_click=reset
            )

        # -------------------------------------------------
        # MENJALANKAN ANALISIS
        # -------------------------------------------------

        if run:

            st.session_state.result = None

            if not review.strip():

                st.warning(
                    "Masukkan ulasan terlebih dahulu."
                )

            else:

                try:

                    with st.spinner(
                        "Menganalisis ulasan pengguna..."
                    ):

                        st.session_state.result = infer(
                            review,
                            mode
                        )

                except Exception as error:

                    import traceback

                    st.error(f"Analisis gagal: {error}")

                    st.code(
                    traceback.format_exc(),
                    language="text"
                    )


# =========================================================
# 21. PANEL KANAN — HASIL ANALISIS
# =========================================================

with right:

    with st.container(border=True):

        st.html("""
        <div class="panel-title">

            <span>▥</span>

            Hasil Analisis

        </div>
        """)

        active_mode = html.escape(
            mode.split(" — ", 1)[1]
        )

        st.html(f"""
        <div class="modebar">

            Mode Aktif:

            <b>{active_mode}</b>

        </div>
        """)

        result = st.session_state.result

        # -------------------------------------------------
        # BELUM ADA HASIL
        # -------------------------------------------------

        if result is None:

            st.html("""
            <div class="empty">

                <h3>Belum Ada Hasil Analisis</h3>

                Pilih mode analisis, masukkan ulasan,

                kemudian klik <b>Analisis Ulasan</b>.

            </div>
            """)

        # -------------------------------------------------
        # HASIL ANALISIS
        # -------------------------------------------------

        else:

            label = result["label"]

            probs = result["probabilities"]

            color = COLORS[label]

            safe_topic = html.escape(
                str(result["topic"])
            )

            sent_model = (
                "SetFit"
                if mode == MODE1
                else "TF-IDF + SVM"
            )

            topic_model = (
                "BERTopic"
                if mode == MODE1
                else "LDA"
            )

            confidence = (
                f"{probs[label] * 100:.2f}%"
                .replace(".", ",")
                if probs is not None
                else "Tidak tersedia"
            )

            chips = "".join(
                f'<span class="chip">'
                f'{html.escape(str(word))}'
                f'</span>'
                for word in result["words"]
            )

            if not chips:

                chips = (
                    "<p>Tidak ada kata kunci "
                    "representatif.</p>"
                )

            meter = ""

            if probs is not None:

                meter = f"""
                <div class="bar-bg"
                     style="margin-top:12px">

                    <div class="bar-fill"
                         style="
                         width:{probs[label] * 100:.3f}%;
                         background:{color};
                         ">

                    </div>

                </div>
                """

            bg = {

                "Positif": "#EFFBF2",

                "Netral": "#FFFBEA",

                "Negatif": "#FFF2F2"

            }[label]

            c1, c2 = st.columns(
                2,
                gap="small"
            )

            # =============================================
            # SENTIMENT ANALYSIS
            # =============================================

            with c1:

                st.html(f"""
                <div class="result"
                     style="
                     background:{bg};
                     border-color:{color}44;
                     ">

                    <h3>

                        ◉ Sentiment Analysis — {sent_model}

                    </h3>

                    <h2 style="
                        color:{color};
                        font-size:42px;
                        ">

                        {label}

                    </h2>

                    <p>Confidence Score</p>

                    <h2>{confidence}</h2>

                    {meter}

                </div>
                """)

            # =============================================
            # TOPIC MODELING
            # =============================================

            with c2:

                st.html(f"""
                <div class="result"
                     style="
                     background:#EDF6FF;
                     border-color:#B4D5FF;
                     ">

                    <h3>

                        ▱ Topic Modeling — {topic_model}

                    </h3>

                    <h2 style="font-size:25px">

                        {safe_topic}

                    </h2>

                    <p>

                        Topic ID: {result["topic_id"]}

                    </p>

                    <p>Kata Kunci Representatif</p>

                    {chips}

                </div>
                """)

            # =============================================
            # DISTRIBUSI PROBABILITAS
            # =============================================

            bars = ""

            if probs is not None:

                for name in LABELS:

                    probability = (
                        probs[name] * 100
                    )

                    percentage = (
                        f"{probability:.2f}%"
                        .replace(".", ",")
                    )

                    bars += f"""
                    <div class="bar-row">

                        <span>{name}</span>

                        <div class="bar-bg">

                            <div class="bar-fill"
                                 style="
                                 width:{probability:.3f}%;
                                 background:{COLORS[name]};
                                 ">

                            </div>

                        </div>

                        <span>{percentage}</span>

                    </div>
                    """

            else:

                bars = (
                    "Probabilitas tidak tersedia "
                    "pada konfigurasi model ini."
                )

            st.html(f"""
            <div class="prob-panel">

                <div class="panel-title"
                     style="font-size:20px">

                    <span>▥</span>

                    Distribusi Probabilitas Sentimen

                </div>

                {bars}

            </div>
            """)

            # =============================================
            # RINGKASAN ANALISIS
            # =============================================

            summary = (

                f"Model <b>{sent_model}</b> "

                f"mengklasifikasikan ulasan pengguna "

                f"ke dalam sentimen "

                f"<b style='color:{color}'>"

                f"{label.lower()}</b>. "

            )

            if result["topic_id"] == -1:

                summary += (

                    f"Model <b>{topic_model}</b> "

                    f"belum dapat mengidentifikasi "

                    f"topik ulasan secara spesifik."

                )

            else:

                summary += (

                    f"Model <b>{topic_model}</b> "

                    f"mengidentifikasi topik "

                    f"<b>{safe_topic}</b>."

                )

            if probs is not None:

                summary += (

                    f" Probabilitas sentimen "

                    f"yang diprediksi adalah "

                    f"<b>{confidence}</b>."

                )

            if result["words"]:

                safe_words = html.escape(
                    ", ".join(result["words"])
                )

                summary += (

                    f" Kata kunci representatif "

                    f"meliputi <b>{safe_words}</b>."

                )

            st.html(f"""
            <div class="summary">

                <div class="panel-title"
                     style="font-size:20px">

                    <span style="color:#6240D9">

                        ▤

                    </span>

                    Ringkasan Analisis

                </div>

                {summary}

            </div>
            """)


# =========================================================
# 22. FOOTER WEBSITE
# =========================================================

st.html("""
<div class="footer">

    <b>

        PLN Mobile Sentiment &amp; Topic Analytics

    </b>

    <br>

    Natural Language Processing

    &nbsp; | &nbsp;

    SetFit · BERTopic · TF-IDF · SVM · LDA

</div>
""")
