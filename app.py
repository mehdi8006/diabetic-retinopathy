
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from io import BytesIO

# ==============================
# PAGE CONFIGURATION
# ==============================

st.set_page_config(
    page_title="Diabetic Retinopathy AI",
    page_icon="",
    layout="wide"
)

GRADES = [
    "Grade 0 - No DR",
    "Grade 1 - Mild",
    "Grade 2 - Moderate",
    "Grade 3 - Severe",
    "Grade 4 - Proliferative DR"
]

# ==============================
# LOAD MODEL
# ==============================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model.h5",
        compile=False
    )

model = load_model()

# ==============================
# HEADER
# ==============================

st.title("Diabetic Retinopathy Detection")
st.caption("AI-powered retinal image analysis")

st.divider()

# ==============================
# TWO-COLUMN LAYOUT
# ==============================

left_col, right_col = st.columns(
    [1.2, 1],
    gap="large"
)

with left_col:

    st.subheader("📷 Retinal Image")

    uploaded_file = st.file_uploader(
        "Upload retinal fundus image",
        type=["png", "jpg", "jpeg"],
        key="retinal_uploader"
    )

    if uploaded_file is not None:

        try:
            # Read uploaded image
            image_bytes = uploaded_file.getvalue()

            image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            image.load()

            # Convert to NumPy array for display
            image_array = np.asarray(
                image,
                dtype=np.uint8
            )

            # Display image
            st.image(
                image_array,
                caption="Uploaded retinal image",
                channels="RGB",
                use_container_width=True
            )

            st.caption(
                f"Image size: {image.width} × {image.height}"
            )

            # Clear old result when image changes
            current_file = (
                uploaded_file.name,
                len(image_bytes)
            )

            if st.session_state.get("current_file") != current_file:
                st.session_state["result"] = None
                st.session_state["current_file"] = current_file

            # Analyze button
            analyze = st.button(
                " Analyze Image",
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
                        st.error(
                            "Expected 5 model outputs."
                        )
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
                        st.error(
                            "Invalid model prediction."
                        )
                        st.stop()

                    probabilities /= total

                    predicted_grade = int(
                        np.argmax(probabilities)
                    )

                    confidence = (
                        probabilities[predicted_grade] * 100
                    )

                    # Save result
                    st.session_state["result"] = {
                        "grade": predicted_grade,
                        "confidence": confidence,
                        "probabilities": probabilities
                    }

        except Exception as e:

            st.error(
                f"Unable to load or analyze image: {e}"
            )

    else:

        st.info(
            "Upload a retinal image to start analysis."
        )

        st.session_state["result"] = None
        st.session_state["current_file"] = None


# ==============================
# RIGHT COLUMN - STATISTICS
# ==============================

with right_col:

    st.subheader("📊 Analysis Statistics")

    result = st.session_state.get("result")

    if result is not None:

        predicted_grade = result["grade"]
        confidence = result["confidence"]
        probabilities = result["probabilities"]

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
            "Statistics will appear here "
            "after clicking Analyze Image."
        )

        st.markdown("### Severity levels")

        for grade in GRADES:
            st.write("•", grade)


# ==============================
# FOOTER
# ==============================

st.divider()

st.caption(
    "Research demonstration only. "
    "This AI result is not a medical diagnosis."
)
