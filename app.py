
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from io import BytesIO

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Diabetic Retinopathy AI",
    page_icon="👁️",
    layout="wide"
)

GRADES = [
    "Grade 0 - No DR",
    "Grade 1 - Mild",
    "Grade 2 - Moderate",
    "Grade 3 - Severe",
    "Grade 4 - Proliferative DR"
]

# ==========================================
# 2. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model.h5",
        compile=False
    )

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# ==========================================
# 3. HEADER
# ==========================================

st.title("Diabetic Retinopathy Detection")
st.caption("AI-powered retinal image analysis")

st.divider()

# ==========================================
# 4. TWO COLUMNS
# ==========================================

left_col, right_col = st.columns(
    [1.2, 1],
    gap="large"
)

# ==========================================
# 5. LEFT COLUMN - IMAGE
# ==========================================

with left_col:

    st.subheader("📷 Retinal Image")

    uploaded_file = st.file_uploader(
        "Upload retinal fundus image",
        type=["png", "jpg", "jpeg"],
        key="retinal_uploader"
    )

    if uploaded_file is not None:

        try:
            # Read image bytes
            image_bytes = uploaded_file.getvalue()

            # Decode image
            image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            image.load()

            # Resize image for preview only
            preview = image.copy()
            preview.thumbnail((900, 700))

            # Convert to PNG bytes
            png_buffer = BytesIO()

            preview.save(
                png_buffer,
                format="PNG"
            )

            png_bytes = png_buffer.getvalue()

            # Display image
            st.image(
                png_bytes,
                caption="Uploaded retinal image",
                output_format="PNG",
                use_container_width=True
            )

            st.caption(
                f"Image size: {image.width} × {image.height}"
            )

            # Detect new uploaded image
            current_file = (
                uploaded_file.name,
                len(image_bytes),
                hash(image_bytes)
            )

            if st.session_state.get("current_file") != current_file:

                st.session_state["current_file"] = current_file
                st.session_state["result"] = None

            # Analyze button
            analyze = st.button(
                "🔍 Analyze Image",
                type="primary",
                use_container_width=True
            )

            if analyze:

                with st.spinner("Analyzing retinal image..."):

                    # Same preprocessing as training
                    img = image.resize(
                        (224, 224),
                        Image.Resampling.LANCZOS
                    )

                    img = np.asarray(
                        img,
                        dtype=np.uint8
                    )

                    img = np.expand_dims(
                        img,
                        axis=0
                    )

                    # Model prediction
                    prediction = model.predict(
                        img,
                        verbose=0
                    )[0]

                    if len(prediction) != 5:
                        st.error("Expected 5 model outputs.")
                        st.stop()

                    # Cumulative output conversion
                    q = np.clip(
                        prediction,
                        0,
                        1
                    )

                    q = np.minimum.accumulate(q)

                    probabilities = np.array([
                        q[0] - q[1],
                        q[1] - q[2],
                        q[2] - q[3],
                        q[3] - q[4],
                        q[4]
                    ])

                    probabilities = np.clip(
                        probabilities,
                        0,
                        1
                    )

                    total = probabilities.sum()

                    if total <= 0:
                        st.error("Invalid model prediction.")
                        st.stop()

                    probabilities /= total

                    predicted_grade = int(
                        np.argmax(probabilities)
                    )

                    confidence = (
                        probabilities[predicted_grade] * 100
                    )

                    # Save prediction
                    st.session_state["result"] = {
                        "grade": predicted_grade,
                        "confidence": float(confidence),
                        "probabilities": probabilities.tolist()
                    }

        except Exception as e:

            st.error(
                f"Image processing error: {e}"
            )

            st.session_state["result"] = None

    else:

        st.info(
            "Upload a retinal fundus image to start."
        )

        st.session_state["result"] = None
        st.session_state["current_file"] = None


# ==========================================
# 6. RIGHT COLUMN - STATISTICS
# ==========================================

with right_col:

    st.subheader("📊 Analysis Statistics")

    result = st.session_state.get("result")

    if result is not None:

        predicted_grade = result["grade"]
        confidence = result["confidence"]
        probabilities = np.array(
            result["probabilities"]
        )

        st.success("Analysis completed!")

        st.markdown("### Predicted result")

        st.metric(
            "DR Severity",
            GRADES[predicted_grade],
            f"{confidence:.2f}% confidence"
        )

        st.divider()

        st.markdown("### Grade distribution")

        for i, probability in enumerate(probabilities):

            st.write(
                f"**{GRADES[i]}** — "
                f"{probability * 100:.2f}%"
            )

            st.progress(
                float(probability)
            )

        st.divider()

        st.markdown("### Summary")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Grade",
                f"{predicted_grade}/4"
            )

        with col2:

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

    else:

        st.info(
            "Statistics will appear here after "
            "clicking Analyze Image."
        )

        st.markdown("### Severity levels")

        for grade in GRADES:
            st.write("•", grade)


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "Research demonstration only. "
    "This AI result is not a medical diagnosis."
)
