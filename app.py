
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Diabetic Retinopathy AI",
    page_icon="👁️",
    layout="centered"
)

GRADES = [
    "Grade 0 - No DR",
    "Grade 1 - Mild",
    "Grade 2 - Moderate",
    "Grade 3 - Severe",
    "Grade 4 - Proliferative DR"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model.h5",
        compile=False
    )

model = load_model()

st.title("👁️ Diabetic Retinopathy Detection")
st.write("Upload a retinal fundus image to analyze its severity.")

uploaded_file = st.file_uploader(
    "Upload retinal image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded retinal image",
             use_container_width=True)

    if st.button("Analyze Image", type="primary"):

        with st.spinner("Analyzing image..."):

            # Same preprocessing as training
            img = image.resize((224, 224), Image.Resampling.LANCZOS)

            img = np.array(img, dtype=np.uint8)
            img = np.expand_dims(img, axis=0)

            # Model prediction
            prediction = model.predict(img, verbose=0)[0]

            if len(prediction) != 5:
                st.error("Expected 5 model outputs.")
                st.stop()

            # Convert cumulative outputs to grade probabilities
            q = np.clip(prediction, 0, 1)
            q = np.minimum.accumulate(q)

            probabilities = np.array([
                q[0] - q[1],
                q[1] - q[2],
                q[2] - q[3],
                q[3] - q[4],
                q[4]
            ])

            probabilities = np.clip(probabilities, 0, 1)
            probabilities /= probabilities.sum()

            predicted_grade = int(np.argmax(probabilities))
            confidence = probabilities[predicted_grade] * 100

        st.success("Analysis completed!")

        st.subheader("Prediction")

        st.metric(
            "Predicted Grade",
            GRADES[predicted_grade],
            f"{confidence:.2f}%"
        )

        st.subheader("Grade probabilities")

        for i, probability in enumerate(probabilities):

            st.write(
                f"{GRADES[i]}: {probability * 100:.2f}%"
            )

            st.progress(float(probability))

        st.warning(
            "Research demonstration only. "
            "This result is not a medical diagnosis."
        )
