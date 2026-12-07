import os
import io
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Deteksi Kerusakan Jalan - YOLO11n",
    page_icon="🛣️",
    layout="wide",
)

st.title("🛣️ Deteksi & Klasifikasi Kerusakan Jalan (YOLO11n)")
st.caption("IS 794 Deep Learning — Group 7 | Wilayah Tangerang Raya")

# Sidebar konfigurasi
st.sidebar.header("Pengaturan Model")
default_model_path = os.path.join(os.path.dirname(__file__), "best_yolo11n_road_final.pt")
model_path = st.sidebar.text_input("Path Model (.pt)", value=default_model_path)
conf_threshold = st.sidebar.slider("Confidence Threshold", min_value=0.10, max_value=0.90, value=0.25, step=0.05)


@st.cache_resource
def load_model(path: str):
    return YOLO(path)


if not os.path.exists(model_path):
    st.error(f"File model tidak ditemukan di: `{model_path}`")
    st.info("Pastikan file `best_yolo11n_road_final.pt` berada di folder yang sama dengan `app.py`.")
    st.stop()

model = load_model(model_path)

uploaded_file = st.file_uploader(
    "Upload foto permukaan jalan (.jpg, .jpeg, .png, .webp)",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Mendeteksi kondisi jalan..."):
        results = model.predict(image, conf=conf_threshold, verbose=False)
        res = results[0]
        plotted_bgr = res.plot()
        plotted_rgb = Image.fromarray(plotted_bgr[:, :, ::-1])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Gambar Asli")
        st.image(image, use_container_width=True)
    with col2:
        st.subheader("Hasil Deteksi YOLO11n")
        st.image(plotted_rgb, use_container_width=True)

    # Ringkasan deteksi
    st.divider()
    st.subheader("Ringkasan Hasil Deteksi")

    boxes = res.boxes
    if boxes is not None and len(boxes) > 0:
        rows = []
        for box in boxes:
            cls_id = int(box.cls[0])
            cls_name = res.names[cls_id]
            conf = float(box.conf[0])
            rows.append({"Kelas": cls_name, "Confidence": round(conf, 4)})

        df_det = pd.DataFrame(rows)
        summary = df_det.groupby("Kelas", as_index=False).agg(
            Jumlah=("Kelas", "count"),
            Rata_Confidence=("Confidence", "mean"),
        )
        summary["Rata_Confidence"] = summary["Rata_Confidence"].map(lambda x: f"{x:.2%}")

        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**Rekap per Kelas:**")
            st.dataframe(summary, use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Detail Bounding Box:**")
            df_display = df_det.copy()
            df_display["Confidence"] = df_display["Confidence"].map(lambda x: f"{x:.2%}")
            st.dataframe(df_display, use_container_width=True, hide_index=True)

        # Tombol download gambar hasil deteksi
        buf = io.BytesIO()
        plotted_rgb.save(buf, format="PNG")
        st.download_button(
            label="⬇️ Download Gambar Hasil Deteksi",
            data=buf.getvalue(),
            file_name=f"deteksi_{uploaded_file.name}.png",
            mime="image/png",
        )
    else:
        st.warning("Tidak ada objek kerusakan jalan yang terdeteksi pada threshold ini. Coba turunkan Confidence Threshold di sidebar.")
else:
    st.info("Silakan upload foto jalan untuk memulai deteksi.")
