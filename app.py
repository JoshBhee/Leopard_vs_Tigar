import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers
from PIL import Image
import numpy as np

# Must match the exact custom layer used during training
class DistanceLayer(layers.Layer):
    def __init__(self, embedding_dim, **kwargs):
        super().__init__(**kwargs)
        self.centroid = self.add_weight(
            shape=(embedding_dim,), initializer='zeros', trainable=False, name='centroid'
        )

    def call(self, embeddings):
        diff = embeddings - self.centroid
        distance = tf.norm(diff, axis=1, keepdims=True)
        return distance

# Paste the exact number printed in Colab Step 11
DISTANCE_THRESHOLD = 22.9557  # <-- REPLACE with your actual printed value

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        'leopard_vs_tiger_model.keras',
        custom_objects={'DistanceLayer': DistanceLayer}
    )

model = load_model()

st.title("Leopard vs Tiger Classifier")
st.write("Upload a clear image to check if it's a Leopard or Tiger.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

        img = image.resize((224, 224))
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        class_pred, distance_pred = model.predict(img_array, verbose=0)
        prediction = float(class_pred[0][0])
        distance = float(distance_pred[0][0])

        if distance > DISTANCE_THRESHOLD:
            st.error(
                "⚠️ Invalid Image\n\n"
                "This image does not appear to be either:\n\n"
                "• Leopard\n\n"
                "• Tiger\n\n"
                "Please upload a clearer image."
            )
        else:
            # EDIT if your printed class_indices order differs
            if prediction > 0.5:
                label = "Tiger"
                confidence = prediction * 100
            else:
                label = "Leopard"
                confidence = (1 - prediction) * 100

            st.subheader(f"Prediction: {label}")
            st.write(f"Confidence: {confidence:.2f}%")

    except Exception as e:
        st.error(f"Something went wrong processing this image: {e}")
