import os
import json
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Kemik Kırık - Çatlak Tespiti",
    page_icon="🦴",
    layout="centered"
)

TR_LABELS = {
    "fractured": "Kırık / Hasar Tespit Edildi",
    "not fractured": "Sağlam (Kırık Tespit Edilmedi)",
    "Catlak": "Çatlak (Kılcal Kırık)",
    "Kirik": "Kırık",
    "Saglam": "Sağlam (Hasar Yok)",
    "Avulsion fracture": "Avülsiyon (Kopma) Kırığı",
    "Comminuted fracture": "Parçalı Kırık",
    "Fracture Dislocation": "Kırıklı Çıkık",
    "Greenstick fracture": "Yaş Ağaç Kırığı",
    "Hairline Fracture": "Çatlak (Kılcal Kırık)",
    "Impacted fracture": "Gömülü (İmpakte) Kırık",
    "Longitudinal fracture": "Boyuna (Longitudinal) Kırık",
    "Oblique fracture": "Eğik (Oblik) Kırık",
    "Pathological fracture": "Patolojik Kırık",
    "Spiral Fracture": "Spiral Kırık",
}

DEFAULT_10_CLASSES = [
    "Avulsion fracture",
    "Comminuted fracture",
    "Fracture Dislocation",
    "Greenstick fracture",
    "Hairline Fracture",
    "Impacted fracture",
    "Longitudinal fracture",
    "Oblique fracture",
    "Pathological fracture",
    "Spiral Fracture",
]

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

def load_classes(json_name, fallback):
    path = os.path.join(MODELS_DIR, json_name)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return fallback

V4_PATH = os.path.join(MODELS_DIR, "en_iyi_model_v4_3sinif.keras")
V3_PATH = os.path.join(MODELS_DIR, "en_iyi_model_v3.keras")
V2_PATH = os.path.join(MODELS_DIR, "en_iyi_model_v2.keras")
V1_PATH = os.path.join(MODELS_DIR, "en_iyi_model.keras")
if not os.path.exists(V1_PATH):
    V1_PATH = os.path.join(MODELS_DIR, "en_iyi_model.h5")

MODES = {}

if os.path.exists(V4_PATH):
    MODES["v4 — DenseNet121 (3 Sınıf: Sağlam / Çatlak / Kırık — %98.29 Test) + Alt Tür"] = {"type": "v4"}

if os.path.exists(V3_PATH) and (os.path.exists(V2_PATH) or os.path.exists(V1_PATH)):
    MODES["2 Aşamalı Analiz (v3 Kırık/Sağlam → Kırık Varsa Alt Tür)"] = {"type": "cascade"}

if os.path.exists(V3_PATH):
    MODES["v3 — DenseNet121 (Kırık / Sağlam — %98.61 Test)"] = {"type": "v3"}

if os.path.exists(V2_PATH):
    MODES["v2 — DenseNet121 (10 Kırık Türü — Fine-Tuning)"] = {"type": "v2"}

if os.path.exists(V1_PATH):
    MODES["v1 — MobileNetV2 (10 Kırık Türü — Baz Model)"] = {"type": "v1"}

@st.cache_resource
def get_model(path):
    return load_model(path)

def preprocess_for_model(pil_img, use_clahe=False):
    if use_clahe:
        gray = pil_img.convert("L")
        try:
            import cv2
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            arr = clahe.apply(np.array(gray))
            arr = cv2.resize(arr, (224, 224), interpolation=cv2.INTER_AREA)
            arr_rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB).astype(np.float32)
            return np.expand_dims(arr_rgb, axis=0)
        except ImportError:
            eq = ImageOps.equalize(gray).convert("RGB").resize((224, 224))
            return np.expand_dims(np.array(eq, dtype=np.float32), axis=0)
    else:
        resized = pil_img.convert("RGB").resize((224, 224))
        return np.expand_dims(np.array(resized, dtype=np.float32), axis=0)

def show_subtypes(img):
    sub_path = V2_PATH if os.path.exists(V2_PATH) else V1_PATH
    if not os.path.exists(sub_path):
        return
    use_clahe = os.path.exists(V2_PATH)
    m_sub = get_model(sub_path)
    c_sub = load_classes("class_names.json", DEFAULT_10_CLASSES)
    p_sub = m_sub.predict(preprocess_for_model(img, use_clahe))[0]

    st.subheader("2. Aşama: Olası Kırık Alt Türleri")
    for idx in np.argsort(p_sub)[::-1][:3]:
        en_n = c_sub[idx]
        tr_n = TR_LABELS.get(en_n, en_n)
        st.write(f"**{tr_n}** ({en_n}): %{p_sub[idx]*100:.2f}")
        st.progress(float(p_sub[idx]))

st.title("🦴 Röntgen Görüntülerinden Kemik Hasarı Tespiti")
st.write("Bir röntgen (X-Ray) görüntüsü yükleyin; derin öğrenme modeli hasar durumunu analiz etsin.")

if not MODES:
    st.warning("`models/` klasöründe eğitilmiş model dosyası bulunamadı.")
    st.stop()

selected_label = st.selectbox("Analiz Modu / Model Seçin:", list(MODES.keys()))
mode_type = MODES[selected_label]["type"]

uploaded_file = st.file_uploader("Röntgen görüntüsü seçin", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    try:
        st.image(img, caption="Yüklenen Röntgen Görüntüsü", width="stretch")
    except TypeError:
        st.image(img, caption="Yüklenen Röntgen Görüntüsü", use_column_width=True)

    if mode_type == "v4":
        model = get_model(V4_PATH)
        class_names = load_classes("class_names_v4.json", ["Catlak", "Kirik", "Saglam"])
        preds = model.predict(preprocess_for_model(img, False))[0]
        top_idx = int(np.argmax(preds))
        en_name = class_names[top_idx]
        tr_name = TR_LABELS.get(en_name, en_name)
        conf = float(preds[top_idx]) * 100

        st.subheader("1. Aşama: 3 Sınıflı Hasar Tespiti (v4 — %98.29 Test)")
        if en_name.lower() == "saglam":
            st.success(f"**Sonuç:** {tr_name} — Güven: %{conf:.2f}")
        elif en_name.lower() == "catlak":
            st.warning(f"**Sonuç:** {tr_name} — Güven: %{conf:.2f}")
        else:
            st.error(f"**Sonuç:** {tr_name} Tespit Edildi — Güven: %{conf:.2f}")

        st.subheader("Sınıf Olasılıkları (Sağlam / Kırık / Çatlak)")
        for idx in np.argsort(preds)[::-1]:
            en_n = class_names[idx]
            tr_n = TR_LABELS.get(en_n, en_n)
            st.write(f"**{tr_n}**: %{preds[idx]*100:.2f}")
            st.progress(float(preds[idx]))

        # Kırık tespit edilirse otomatik olarak 2. aşama alt tür tahminini göster
        if en_name.lower() == "kirik":
            show_subtypes(img)

    elif mode_type == "cascade":
        m3 = get_model(V3_PATH)
        c3 = load_classes("class_names_v3.json", ["fractured", "not fractured"])
        p3 = m3.predict(preprocess_for_model(img, False))[0]
        idx3 = int(np.argmax(p3))
        en3 = c3[idx3]
        conf3 = float(p3[idx3]) * 100

        st.subheader("1. Aşama: Genel Hasar Taraması (v3 — %98.61 Test)")
        if en3.lower() == "fractured":
            st.error(f"**Kemik Hasarı Tespit Edildi** — Güven: %{conf3:.2f}")
            show_subtypes(img)
        else:
            st.success(f"**Sağlam (Kırık / Çatlak Tespit Edilmedi)** — Güven: %{conf3:.2f}")
            for idx in np.argsort(p3)[::-1]:
                en_n = c3[idx]
                tr_n = TR_LABELS.get(en_n, en_n)
                st.write(f"**{tr_n}**: %{p3[idx]*100:.2f}")
                st.progress(float(p3[idx]))

    else:
        if mode_type == "v3":
            path, use_clahe = V3_PATH, False
            class_names = load_classes("class_names_v3.json", ["fractured", "not fractured"])
            is_binary = True
        elif mode_type == "v2":
            path, use_clahe = V2_PATH, True
            class_names = load_classes("class_names.json", DEFAULT_10_CLASSES)
            is_binary = False
        else:
            path, use_clahe = V1_PATH, False
            class_names = load_classes("class_names.json", DEFAULT_10_CLASSES)
            is_binary = False

        model = get_model(path)
        preds = model.predict(preprocess_for_model(img, use_clahe))[0]
        top_idx = int(np.argmax(preds))
        en_name = class_names[top_idx]
        tr_name = TR_LABELS.get(en_name, en_name)
        conf = float(preds[top_idx]) * 100

        if is_binary and en_name.lower() == "fractured":
            st.error(f"**Sonuç ({selected_label}):** {tr_name} ({en_name})")
        else:
            st.success(f"**Sonuç ({selected_label}):** {tr_name} ({en_name})")
        st.info(f"**Güven Skoru:** %{conf:.2f}")

        top_k = len(class_names) if is_binary else min(3, len(class_names))
        st.subheader("Olasılık Dağılımı" if is_binary else "En Yüksek 3 Olasılık")
        for idx in np.argsort(preds)[::-1][:top_k]:
            en_n = class_names[idx]
            tr_n = TR_LABELS.get(en_n, en_n)
            st.write(f"**{tr_n}** ({en_n}): %{preds[idx]*100:.2f}")
            st.progress(float(preds[idx]))
