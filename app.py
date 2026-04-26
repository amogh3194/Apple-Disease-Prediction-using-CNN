import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

# --- Page Configuration ---
st.set_page_config(
    page_title="TerraX | IIT Roorkee",
    page_icon="🍎",
    layout="wide"
)

# --- Enhanced Styling for TerraX Branding ---
st.markdown("""
    <style>
    .stApp {
        background-color: #0E1117; 
        color: #FFFFFF;
    }
    
    html, body, [class*="css"] {
        font-size: 22px !important; 
    }

    /* TerraX Title */
    .main-title {
        font-size: 85px !important;
        font-weight: 900;
        color: #FFFFFF !important;
        margin-bottom: 0px;
        text-align: center;
        letter-spacing: -2px;
        line-height: 1;
    }

    /* IIT Roorkee Sub-heading */
    .iit-title {
        font-size: 32px !important;
        font-weight: 500;
        color: #00FFAA;
        text-align: center;
        margin-top: 0px;
        margin-bottom: 50px;
        letter-spacing: 1px;
    }

    /* Result Result Text */
    .result-font {
        font-size: 55px !important;
        font-weight: 700;
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        margin-top: 20px;
    }

    /* Green Confidence Score */
    .confidence-text {
        font-size: 60px !important;
        font-weight: 800;
        color: #2ECC71 !important; 
        text-align: center;
        line-height: 1;
    }

    .stTabs [data-baseweb="tab"] {
        font-size: 28px !important;
        color: #FFFFFF !important;
        font-weight: 600;
    }
    
    .status-healthy { background-color: #1B5E20; color: #FFFFFF; border: 2px solid #2ECC71; }
    .status-warning { background-color: #7B1113; color: #FFFFFF; border: 2px solid #FF4B4B; }
    
    </style>
    """, unsafe_allow_html=True)

# --- Disease Knowledge Base ---
DISEASE_DATA = {
    'Apple Scab': {
        'sci': 'Venturia inaequalis',
        'cause': 'A fungal pathogen that survives winter in fallen leaves and infects new growth during wet springs.',
        'symptoms': ['Olive-green velvety spots', 'Corky lesions on fruit', 'Early leaf drop'],
        'prevention': ['Rake and destroy fallen leaves', 'Improve air circulation via pruning', 'Apply fungicides during green tip stage']
    },
    'Black Rot': {
        'sci': 'Botryosphaeria obtusa',
        'cause': 'A fungus entering through wounds; thrives in warm, humid weather.',
        'symptoms': ['Frogeye leaf spots', 'Mummified fruit on branches', 'Cankers on wood'],
        'prevention': ['Prune dead wood and cankers', 'Remove all mummified fruit', 'Manage pests to reduce entry wounds']
    },
    'Cedar Apple Rust': {
        'sci': 'Gymnosporangium juniperi-virginianae',
        'cause': 'A fungus requiring both Apple and Cedar trees to complete its life cycle.',
        'symptoms': ['Bright orange-yellow spots on upper leaf', 'Tube-like structures underneath', 'Premature defoliation'],
        'prevention': ['Remove nearby red cedars', 'Plant rust-resistant varieties', 'Apply Myclobutanil early spring']
    },
    'Healthy': {
        'sci': 'Malus domestica (Clean)',
        'cause': 'Optimal management and healthy environment.',
        'symptoms': ['Uniform vibrant green color', 'Smooth margins', 'Structural integrity'],
        'prevention': ['Consistent soil testing', 'Watering at the tree base', 'Regular seasonal pruning']
    }
}

# --- Model Loading ---
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('apple_disease_classifier.h5')

model = load_model()
class_names = ['Apple Scab', 'Black Rot', 'Cedar Apple Rust', 'Healthy']

# --- Header Section ---
st.markdown('<p class="main-title">TerraX</p>', unsafe_allow_html=True)
st.markdown('<p class="iit-title">Developed by IIT Roorkee</p>', unsafe_allow_html=True)

col_up, col_res = st.columns([1, 1], gap="large")

with col_up:
    st.markdown("### 📤 Upload Specimen")
    file = st.file_uploader("", type=['jpg', 'png', 'jpeg'])
    if file:
        img = Image.open(file)
        st.image(img, use_container_width=True, caption="Analyzed Leaf Sample")

with col_res:
    st.markdown("### 🔬 Diagnostic Report")
    if file:
        # Preprocessing to match 256x256 training input
        processed = ImageOps.fit(img, (256, 256), Image.Resampling.LANCZOS)
        img_arr = np.asarray(processed) / 255.0
        inp = np.expand_dims(img_arr, axis=0)
        
        # Prediction Engine
        pred = model.predict(inp)
        idx = np.argmax(pred)
        conf = np.max(pred) * 100
        diag = class_names[idx]
        
        # Results Display
        style = "status-healthy" if diag == 'Healthy' else "status-warning"
        st.markdown(f'<p class="result-font {style}">{diag}</p>', unsafe_allow_html=True)
        
        st.markdown(f'<p style="text-align:center; font-size:26px; margin-top:20px;">Confidence Level:</p>', unsafe_allow_html=True)
        st.markdown(f'<p class="confidence-text">{conf:.2f}%</p>', unsafe_allow_html=True)
        
        # Educational Depth Section
        st.divider()
        data = DISEASE_DATA[diag]
        st.markdown(f"**Pathogen:** *{data['sci']}*")
        
        t1, t2, t3 = st.tabs(["🧬 Biology", "📌 Symptoms", "🛡️ Treatment"])
        with t1: st.write(data['cause'])
        with t2: 
            for s in data['symptoms']: st.write(f"✅ {s}")
        with t3:
            for p in data['prevention']: st.write(f"🔹 {p}")
    else:
        st.info("System Ready. Developed for advanced plant pathology analysis.")

st.divider()
st.caption("Training Precision: 96.14% | Dataset: 9,714 images")