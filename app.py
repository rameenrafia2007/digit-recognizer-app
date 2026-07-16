import streamlit as st
import pickle
import numpy as np
from PIL import Image

# Load saved model
model = pickle.load(open('digit_model.pkl', 'rb'))

st.set_page_config(page_title="Digit Recognizer", page_icon="🔢", layout="centered")

# Custom CSS - same theme as spam classifier (Navy/Teal/Beige/Sky Blue)
st.markdown("""
    <style>
    @keyframes gradientShift {
        0% {background-position: 0% 50%;}
        50% {background-position: 100% 50%;}
        100% {background-position: 0% 50%;}
    }
    @keyframes float1 { 0%,100% {transform: translate(0,0);} 50% {transform: translate(30px,40px);} }
    @keyframes float2 { 0%,100% {transform: translate(0,0);} 50% {transform: translate(-40px,30px);} }

    .stApp {
        background: linear-gradient(-45deg, #C8D9E6, #F5EFEB, #A9C6DB, #F5EFEB);
        background-size: 400% 400%;
        animation: gradientShift 18s ease infinite;
    }
    .blob1 { position: fixed; top: -80px; left: -80px; width: 320px; height: 320px; border-radius: 50%;
        background: #567C8D; opacity: 0.25; filter: blur(70px); animation: float1 10s ease-in-out infinite; z-index: 0; }
    .blob2 { position: fixed; bottom: -100px; right: -60px; width: 350px; height: 350px; border-radius: 50%;
        background: #2F4156; opacity: 0.20; filter: blur(80px); animation: float2 12s ease-in-out infinite; z-index: 0; }

    .glass-card {
        position: relative; z-index: 1;
        background: rgba(255, 255, 255, 0.35);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(255, 255, 255, 0.5);
        border-radius: 24px;
        padding: 40px 35px;
        box-shadow: 0 8px 32px rgba(47, 65, 86, 0.25);
        margin-top: 20px;
    }
    h1 { color: #2F4156 !important; text-align: center; font-weight: 800; }
    .subtitle { text-align: center; color: #567C8D; font-size: 16px; margin-bottom: 25px; font-weight: 500; }

    div.stButton > button {
        background: linear-gradient(135deg, #567C8D, #2F4156);
        color: white; border: none; border-radius: 12px;
        padding: 10px 30px; font-size: 16px; font-weight: 600;
        width: 100%; transition: 0.3s;
    }
    div.stButton > button:hover { transform: scale(1.02); }

    .result-box {
        background: rgba(86, 124, 141, 0.15); backdrop-filter: blur(10px);
        border: 1.5px solid #567C8D; color: #2F4156;
        padding: 25px; border-radius: 16px; text-align: center;
        margin-top: 20px;
    }
    </style>
    <div class="blob1"></div>
    <div class="blob2"></div>
""", unsafe_allow_html=True)

st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.title("🔢 Handwritten Digit Recognizer")
st.markdown('<p class="subtitle">Upload an image of a handwritten digit (0-9) to identify it</p>', unsafe_allow_html=True)


def preprocess_image(pil_image):
    """Convert any uploaded image into MNIST-style 28x28 format."""
    img = pil_image.convert('L')  # grayscale
    arr = np.array(img).astype('float32')

    # Auto-invert if background is light (e.g. photo of pen on white paper)
    if arr.mean() > 127:
        arr = 255 - arr

    # Find the digit's bounding box (ignore background)
    mask = arr > 30
    if mask.sum() == 0:
        return None, None

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    digit = arr[rmin:rmax+1, cmin:cmax+1]

    # Resize to fit in a 20x20 box, preserving aspect ratio (like real MNIST prep)
    digit_img = Image.fromarray(digit.astype('uint8'))
    h, w = digit.shape
    if h > w:
        new_h, new_w = 20, max(1, int(w * (20.0 / h)))
    else:
        new_w, new_h = 20, max(1, int(h * (20.0 / w)))
    digit_img = digit_img.resize((new_w, new_h))

    # Paste centered onto a 28x28 black canvas
    canvas = Image.new('L', (28, 28), color=0)
    upper_left = ((28 - new_w) // 2, (28 - new_h) // 2)
    canvas.paste(digit_img, upper_left)

    final_arr = np.array(canvas).astype('float32') / 255.0
    return final_arr.reshape(1, 784), canvas


uploaded_file = st.file_uploader("Choose an image...", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=200)

    if st.button('🔍 Predict Digit'):
        processed, preview = preprocess_image(image)

        if processed is None:
            st.warning("⚠️ Couldn't detect a digit in this image. Try a clearer photo.")
        else:
            prediction = model.predict(processed)[0]
            proba = model.predict_proba(processed)[0]
            confidence = proba[prediction] * 100

            st.markdown(f'<div class="result-box"><h2>Predicted Digit: {prediction}</h2>'
                        f'<p>Confidence: {confidence:.1f}%</p></div>', unsafe_allow_html=True)

            st.image(preview.resize((140, 140)), caption="What the model actually sees (28x28)")

st.markdown('</div>', unsafe_allow_html=True)