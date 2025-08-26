import io
import time
import base64
import tempfile
import requests
import streamlit as st
from PIL import Image, ImageFile
from streamlit_carousel import carousel

st.markdown(
    """
    <style>
    .carousel-caption {
        color: black !important;   /* Force carousel text color to black */
    }
    .carousel-caption h5, .carousel-caption p {
        color: black !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ImageFile.LOAD_TRUNCATED_IMAGES = True

API_URL = "http://localhost:8000"

st.set_page_config(page_title="AI Surveillance", layout="wide")

st.markdown(
    "<h1 style='text-align: center;'>🛡️ AI Surveillance System for Abandoned Objects and Unusual Movements</h1>",
    unsafe_allow_html=True,
)

uploaded_file = st.sidebar.file_uploader(
    "Upload a video file", type=["mp4", "avi", "mov"]
)

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    st.info("Streaming video to FastAPI backend...")

    # send video to FastAPI
    with open(tmp_path, "rb") as f:
        files = {"file": (uploaded_file.name, f, "video/avi")}
        response = requests.post(f"{API_URL}/stream-video", files=files, stream=True)

        if response.status_code == 200:
            stframe = st.empty()

            buffer = b""
            last_update = 0
            target_fps = 60
            frame_interval = 1.0 / target_fps

            for chunk in response.iter_content(chunk_size=1024):
                buffer += chunk

                # split frames by boundary
                while b"--frame" in buffer:
                    parts = buffer.split(b"--frame", 1)
                    frame_data = parts[0]
                    buffer = parts[1]

                    if b"Content-Type: image/jpeg" in frame_data:
                        # extract JPEG payload
                        jpg_start = frame_data.find(b"\r\n\r\n") + 4
                        jpg_bytes = frame_data[jpg_start:]

                        try:
                            img = Image.open(io.BytesIO(jpg_bytes))

                            now = time.time()
                            if (
                                now - last_update >= frame_interval
                            ):  # control playback speed
                                stframe.image(img, use_container_width=False)

                        except Exception:
                            continue
        else:
            st.error(f"Error: {response.text}")

    # --- fetch alert images after processing ---
    alert_res = requests.get(f"{API_URL}/alerts").json()

    if "images" in alert_res and len(alert_res["images"]) > 0:
        st.subheader(f"🚨Alerts Detected: {len(alert_res['images'])} frames")

        # build carousel items
        items = []
        for i, img_info in enumerate(alert_res["images"]):
            img_b64 = img_info["data"]
            img_src = f"data:image/jpeg;base64,{img_b64}"
            items.append(
                dict(title=f"Alert Frame {i+1}", text=img_info["filename"], img=img_src)
            )

        carousel(items=items)

    else:
        st.subheader("No alert frames detected.")
