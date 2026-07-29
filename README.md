Leopard vs Tiger Classifier

A CNN-based web app (MobileNetV2 transfer learning) that classifies animal images as Leopard or Tiger, deployed via Streamlit.

Live App: https://lvstigar-groupwork.streamlit.app/
GitHub Repo: [PASTE YOUR REPO URL HERE]

Description
Trained on the "Big Cats Image Classification" dataset (Kaggle), filtered to Leopard and Tiger categories. Users upload an image and receive a prediction with a confidence score. The app also detects and rejects images that don't resemble either animal, using a distance-based similarity check rather than forcing a guess.
Technologies
Python, TensorFlow/Keras, MobileNetV2, Streamlit, NumPy, Pillow, Git & GitHub

How to Run Locally
git clone [PASTE YOUR REPO URL HERE]
cd [YOUR REPO NAME]
pip install -r requirements.txt
streamlit run app.py

How to Use
Open the deployed app
Upload a clear image (JPG/PNG)
View the predicted animal and confidence score
Unrelated images (not a Leopard or Tiger) are flagged as invalid instead of forcing an answer

Project Files
app.py — application source code
leopard_vs_tiger_model.keras — trained model (classification + built-in image validity check)
requirements.txt — dependencies
