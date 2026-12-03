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

DEFAULT_CLASSES = list(TR_LABELS.keys())

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
CLASSES_PATH = os.path.join(MODELS_DIR, "class_names.json")

if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        CLASS_NAMES = json.load(f)
else:
    CLASS_NAMES = DEFAULT_CLASSES

AVAILABLE_MODELS = {}
if os.path.exists(os.path.join(MODELS_DIR, "en_iyi_model.keras")):
    AVAILABLE_MODELS["v1 — MobileNetV2 (Baz Model)"] = (
        os.path.join(MODELS_DIR, "en_iyi_model.keras"),
        False,
    )
elif os.path.exists(os.path.join(MODELS_DIR, "en_iyi_model.h5")):
    AVAILABLE_MODELS["v1 — MobileNetV2 (Baz Model)"] = (
        os.path.join(MODELS_DIR, "en_iyi_model.h5"),
        False,
    )

if os.path.exists(os.path.join(MODELS_DIR, "en_iyi_model_v2.keras")):
    AVAILABLE_MODELS["v2 — DenseNet121 (Fine-Tuning)"] = (
        os.path.join(MODELS_DIR, "en_iyi_model_v2.keras"),
        True,
    )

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
st.write("Bir röntgen (X-Ray) görüntüsü yükleyin; seçtiğiniz model kırık/çatlak türünü tahmin etsin.")

if not AVAILABLE_MODELS:
    st.warning("`models/` klasöründe eğitilmiş model dosyası bulunamadı.")
    st.stop()

selected_label = st.selectbox("Model Seçin:", list(AVAILABLE_MODELS.keys()))
model_path, use_clahe = AVAILABLE_MODELS[selected_label]
model = get_model(model_path)

uploaded_file = st.file_uploader("Röntgen görüntüsü seçin", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    try:
        st.image(img, caption="Yüklenen Röntgen Görüntüsü", use_container_width=True)
    except TypeError:
        st.image(img, caption="Yüklenen Röntgen Görüntüsü", use_column_width=True)

    img_array = preprocess_for_model(img, use_clahe=use_clahe)

    preds = model.predict(img_array)[0]
    top_idx = int(np.argmax(preds))
    en_name = CLASS_NAMES[top_idx]
    tr_name = TR_LABELS.get(en_name, en_name)
    confidence = float(preds[top_idx]) * 100

    st.success(f"**Tahmin Edilen Hasar Türü ({selected_label}):** {tr_name} ({en_name})")
    st.info(f"**Güven Skoru:** %{confidence:.2f}")

    st.subheader("En Yüksek 3 Olasılık")
    top3_idx = np.argsort(preds)[::-1][:3]
    for idx in top3_idx:
        en_n = CLASS_NAMES[idx]
        tr_n = TR_LABELS.get(en_n, en_n)
        st.write(f"**{tr_n}** ({en_n}): %{preds[idx]*100:.2f}")
        st.progress(float(preds[idx]))
