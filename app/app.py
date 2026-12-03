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

AVAILABLE_MODELS = {}

# v3 en yüksek başarımlı model olduğu için varsayılan olarak en üstte yer alır
if os.path.exists(os.path.join(MODELS_DIR, "en_iyi_model_v3.keras")):
    AVAILABLE_MODELS["v3 — DenseNet121 (Kırık / Sağlam — %98.61 Test)"] = {
        "path": os.path.join(MODELS_DIR, "en_iyi_model_v3.keras"),
        "classes": load_classes("class_names_v3.json", ["fractured", "not fractured"]),
        "use_clahe": False,
        "is_binary": True,
    }

if os.path.exists(os.path.join(MODELS_DIR, "en_iyi_model.keras")):
    AVAILABLE_MODELS["v1 — MobileNetV2 (10 Kırık Türü — Baz Model)"] = {
        "path": os.path.join(MODELS_DIR, "en_iyi_model.keras"),
        "classes": load_classes("class_names.json", DEFAULT_10_CLASSES),
        "use_clahe": False,
        "is_binary": False,
    }
elif os.path.exists(os.path.join(MODELS_DIR, "en_iyi_model.h5")):
    AVAILABLE_MODELS["v1 — MobileNetV2 (10 Kırık Türü — Baz Model)"] = {
        "path": os.path.join(MODELS_DIR, "en_iyi_model.h5"),
        "classes": load_classes("class_names.json", DEFAULT_10_CLASSES),
        "use_clahe": False,
        "is_binary": False,
    }

if os.path.exists(os.path.join(MODELS_DIR, "en_iyi_model_v2.keras")):
    AVAILABLE_MODELS["v2 — DenseNet121 (10 Kırık Türü — Fine-Tuning)"] = {
        "path": os.path.join(MODELS_DIR, "en_iyi_model_v2.keras"),
        "classes": load_classes("class_names.json", DEFAULT_10_CLASSES),
        "use_clahe": True,
        "is_binary": False,
    }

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

st.title("🦴 Röntgen Görüntülerinden Kemik Hasarı Tespiti")
st.write("Bir röntgen (X-Ray) görüntüsü yükleyin; seçtiğiniz derin öğrenme modeli analiz etsin.")

if not AVAILABLE_MODELS:
    st.warning("`models/` klasöründe eğitilmiş model dosyası bulunamadı.")
    st.stop()

selected_label = st.selectbox("Model Seçin:", list(AVAILABLE_MODELS.keys()))
cfg = AVAILABLE_MODELS[selected_label]
model = get_model(cfg["path"])
class_names = cfg["classes"]

uploaded_file = st.file_uploader("Röntgen görüntüsü seçin", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    try:
        st.image(img, caption="Yüklenen Röntgen Görüntüsü", use_container_width=True)
    except TypeError:
        st.image(img, caption="Yüklenen Röntgen Görüntüsü", use_column_width=True)

    img_array = preprocess_for_model(img, use_clahe=cfg["use_clahe"])

    preds = model.predict(img_array)[0]
    top_idx = int(np.argmax(preds))
    en_name = class_names[top_idx]
    tr_name = TR_LABELS.get(en_name, en_name)
    confidence = float(preds[top_idx]) * 100

    if cfg["is_binary"] and en_name.lower() == "fractured":
        st.error(f"**Sonuç ({selected_label}):** {tr_name} ({en_name})")
    else:
        st.success(f"**Sonuç ({selected_label}):** {tr_name} ({en_name})")

    st.info(f"**Güven Skoru:** %{confidence:.2f}")

    st.subheader("Olasılık Dağılımı" if cfg["is_binary"] else "En Yüksek 3 Olasılık")
    top_k = len(class_names) if cfg["is_binary"] else min(3, len(class_names))
    top_indices = np.argsort(preds)[::-1][:top_k]
    for idx in top_indices:
        en_n = class_names[idx]
        tr_n = TR_LABELS.get(en_n, en_n)
        st.write(f"**{tr_n}** ({en_n}): %{preds[idx]*100:.2f}")
        st.progress(float(preds[idx]))
