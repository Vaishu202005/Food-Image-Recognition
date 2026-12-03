"""
Universal Food Image Recognition Web Application
Powered by MobileNetV2 + Universal Zero-Shot Vision Architecture
Streamlit Interactive Dashboard
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")
from streamlit.runtime.scriptrunner import get_script_run_ctx

# Auto-launch Streamlit server if executed directly via `python app.py` or VS Code Run button
if __name__ == "__main__" and get_script_run_ctx() is None:
    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", os.path.abspath(__file__)]
    sys.exit(stcli.main())
from PIL import Image
import streamlit as st
import pandas as pd
from model import SmartEnsembleClassifier, UNIVERSAL_FOOD_TAXONOMY

# Page configuration
st.set_page_config(
    page_title="Universal Food Recognition | MobileNetV2",
    page_icon="🍛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom modern CSS styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #E11D48 0%, #F97316 50%, #EAB308 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #64748b;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .food-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 22px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.06);
        margin-bottom: 15px;
    }
    .tag-course {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 700;
        display: inline-block;
        margin-right: 6px;
    }
    .tag-cuisine {
        background-color: #fef3c7;
        color: #92400e;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 700;
        display: inline-block;
        margin-right: 6px;
    }
    .tag-diet {
        background-color: #d1fae5;
        color: #065f46;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 700;
        display: inline-block;
    }
    .badge-confidence {
        background-color: #dbeafe;
        color: #1e40af;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.95rem;
        display: inline-block;
    }
    .metric-box {
        background: #f8fafc;
        border-radius: 12px;
        padding: 12px;
        text-align: center;
        border: 1px solid #e2e8f0;
    }
    .metric-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0f172a;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Initializing Universal Deep Learning Model & Food Taxonomy...")
def load_ensemble():
    """Cache the multi-engine food classifier in memory."""
    return SmartEnsembleClassifier()


def main():
    # Header Section
    st.markdown('<div class="main-header">🍽️ Universal Food Image Recognition</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Identify <b>ANY food</b>: Chaat, Main Courses, Curries, Biryanis, Snacks, Sweets, and Global Cuisines</div>', unsafe_allow_html=True)

    # Initialize model
    classifier = load_ensemble()

    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ Model Settings")
        
        # Engine choice
        engine_mode = st.selectbox(
            "Recognition Engine:",
            (
                "Smart Ensemble (MobileNetV2 + Universal Vision)",
                "Universal Vision (All Foods & Chaats)",
                "MobileNetV2 (121 Categories)"
            ),
            index=0,
            help="Smart Ensemble combines MobileNetV2 CNN with Universal Open-Vocabulary Vision for maximum accuracy on ANY food."
        )

        device_name = str(classifier.device).upper()
        hardware_label = "Apple Silicon GPU (MPS)" if device_name == "MPS" else ("NVIDIA GPU (CUDA)" if device_name == "CUDA" else "CPU")
        st.info(f"**Acceleration:** {hardware_label}\n\n**Coverage:** Universal (Chaat, Main Course, Curries, Sweets & Global)")

        st.markdown("---")
        st.subheader("📥 Input Method")
        input_choice = st.radio(
            "Select how to provide image:",
            ("Upload Image File", "Use Web Camera", "Try Sample Images"),
            index=0
        )

        top_k = st.slider("Number of predictions (Top-K):", min_value=3, max_value=8, value=5)

        # Advanced Open-Vocabulary Query Box
        with st.expander("✨ Custom Food Candidates (Optional)"):
            st.caption("Verify specific custom dishes or regional foods:")
            custom_input = st.text_input("Enter comma-separated food names:", placeholder="e.g. Pani Puri, Bhel Puri, Dahi Puri")
            custom_candidates = [c.strip() for c in custom_input.split(",") if c.strip()] if custom_input else None

    image_to_predict = None
    image_source_name = ""

    # Mode 1: File Uploader
    if input_choice == "Upload Image File":
        uploaded_file = st.file_uploader(
            "Upload any food image (Chaat, Main Course, Street Food, Bakery, etc.)",
            type=["jpg", "jpeg", "png", "webp"]
        )
        if uploaded_file is not None:
            image_to_predict = Image.open(uploaded_file)
            image_source_name = uploaded_file.name

    # Mode 2: Camera Input
    elif input_choice == "Use Web Camera":
        camera_img = st.camera_input("Capture food with your webcam")
        if camera_img is not None:
            image_to_predict = Image.open(camera_img)
            image_source_name = "Camera Snapshot"

    # Mode 3: Sample Images
    elif input_choice == "Try Sample Images":
        sample_dir = os.path.join(os.path.dirname(__file__), "sample_images")
        sample_dict = {
            "🟤 Ulundhu Kali (Traditional Tamil Superfood)": "ulundhu_kali.jpg",
            "🍛 Pav Bhaji (Chaat / Mumbai Street Food)": "pav_bhaji.jpg",
            "🍚 Hyderabadi Biryani (Main Course)": "biryani_main_course.jpg",
            "🍲 Sambar / South Indian Curry": "curry_main_course.jpg",
            "🥟 Samosa (Chaat / Snack)": "samosa.jpg",
            "🥞 Dosa (South Indian Breakfast / Bread)": "dosa.jpg",
            "🍕 Pizza (Italian Main Course)": "pizza.jpg",
            "🍔 Hamburger (Fast Food)": "hamburger.jpg",
            "🍣 Sushi (Japanese)": "sushi.jpg",
            "🧇 Waffles (Dessert / Breakfast)": "waffles.jpg",
            "🍟 French Fries (Snack)": "french_fries.jpg"
        }
        
        selected_sample = st.selectbox("Choose a sample food:", list(sample_dict.keys()))
        sample_filename = sample_dict[selected_sample]
        sample_path = os.path.join(sample_dir, sample_filename)
        
        if os.path.exists(sample_path):
            image_to_predict = Image.open(sample_path)
            image_source_name = sample_filename

    # Prediction & Results Layout
    if image_to_predict is not None:
        col1, col2 = st.columns([1, 1.25], gap="large")

        with col1:
            st.markdown("### 📸 Input Food Image")
            st.image(image_to_predict, use_container_width=True, caption=f"Source: {image_source_name}")
            st.caption(f"Dimensions: {image_to_predict.size[0]} x {image_to_predict.size[1]} px | Mode: {image_to_predict.mode}")

        with col2:
            st.markdown("### 🎯 Food Identification Results")
            
            with st.spinner("Classifying food features across Chaats, Main Courses & Global Cuisines..."):
                predictions = classifier.predict(
                    image_to_predict,
                    top_k=top_k,
                    engine_mode=engine_mode,
                    custom_candidates=custom_candidates
                )

            top = predictions[0]
            confidence = top["confidence_percent"]

            # Main Result Card
            st.markdown(f"""
            <div class="food-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                    <span style="font-size: 1.85rem; font-weight: 800; color: #0f172a;">
                        {top.get('emoji', '🍽️')} {top['food_name']}
                    </span>
                    <span class="badge-confidence">
                        🎯 {confidence:.1f}% Confidence
                    </span>
                </div>
                <div style="margin-bottom: 12px;">
                    <span class="tag-course">📌 {top.get('course', 'Dish')}</span>
                    <span class="tag-cuisine">🌍 {top.get('cuisine', 'Global')}</span>
                    <span class="tag-diet">🥗 {top.get('diet', 'Standard')}</span>
                </div>
                <div style="color: #475569; font-size: 0.92rem; line-height: 1.45;">
                    {top.get('description', '')}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Nutrition Cards Grid
            st.markdown("#### 🥗 Nutritional Breakdown (Estimated)")
            n_col1, n_col2, n_col3, n_col4 = st.columns(4)
            with n_col1:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-value">🔥 {top.get('calories', 'N/A').split()[0]}</div>
                    <div class="metric-label">Calories</div>
                </div>
                """, unsafe_allow_html=True)
            with n_col2:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-value">🥩 {top.get('protein', 'N/A')}</div>
                    <div class="metric-label">Protein</div>
                </div>
                """, unsafe_allow_html=True)
            with n_col3:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-value">🌾 {top.get('carbs', 'N/A')}</div>
                    <div class="metric-label">Carbs</div>
                </div>
                """, unsafe_allow_html=True)
            with n_col4:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-value">🥑 {top.get('fat', 'N/A')}</div>
                    <div class="metric-label">Fats</div>
                </div>
                """, unsafe_allow_html=True)

            # Top-K Probabilities Visualization
            st.markdown(f"#### 📊 Top {len(predictions)} Predictions")
            for item in predictions:
                p_col1, p_col2 = st.columns([2.5, 4.5])
                with p_col1:
                    st.write(f"**{item.get('emoji', '')} {item['food_name']}**")
                    st.caption(f"{item.get('course', '')} • {item.get('cuisine', '')}")
                with p_col2:
                    st.progress(item["confidence"], text=f"{item['confidence_percent']}%")

    else:
        # Placeholder view when no image is selected
        st.info("👈 Please select an image option in the sidebar (Upload an Image, Use Camera, or Select a Sample Image) to recognize any food!")
        
        # Display Feature Grid
        st.markdown("---")
        st.subheader("🌟 Universal Food Recognition Capabilities")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            st.markdown("""
            **🥟 Chaat & Street Food**
            - Pani Puri / Golgappa
            - Bhel Puri & Sev Puri
            - Dahi Puri & Papdi Chaat
            - Pav Bhaji & Vada Pav
            - Aloo Tikki & Misal Pav
            """)
        with f2:
            st.markdown("""
            **🥘 Main Course Curries**
            - Butter Chicken
            - Dal Makhani & Dal Tadka
            - Paneer Butter Masala
            - Palak & Shahi Paneer
            - Rogan Josh & Chicken Curry
            """)
        with f3:
            st.markdown("""
            **🍚 Biryani & Breads**
            - Hyderabadi Chicken Biryani
            - Mutton & Veg Dum Biryani
            - Masala Dosa & Idli
            - Garlic Naan & Roti
            - Aloo Paratha & Poori
            """)
        with f4:
            st.markdown("""
            **🍕 Global & Sweets**
            - Pizza, Pastas & Lasagna
            - Burgers & Sandwiches
            - Sushi & Ramen Noodles
            - Gulab Jamun & Jalebi
            - Rasgulla & Kaju Katli
            """)

    # Expanders for dataset inspection & technical architecture
    st.markdown("---")
    with st.expander("📋 Explore All Supported Food Categories by Course"):
        categories = {}
        for fname, fmeta in UNIVERSAL_FOOD_TAXONOMY.items():
            c = fmeta.get("course", "Other")
            categories.setdefault(c, []).append((fname, fmeta.get("emoji", "🍽️"), fmeta.get("cuisine", "")))

        tab_cols = st.columns(len(categories))
        for col, (cat_name, items) in zip(st.columns(3), list(categories.items())[:3]):
            with col:
                st.markdown(f"**{cat_name}**")
                for item in items:
                    st.write(f"{item[1]} {item[0]} *({item[2]})*")

        for col, (cat_name, items) in zip(st.columns(3), list(categories.items())[3:6]):
            with col:
                st.markdown(f"**{cat_name}**")
                for item in items:
                    st.write(f"{item[1]} {item[0]} *({item[2]})*")

        for col, (cat_name, items) in zip(st.columns(3), list(categories.items())[6:9]):
            with col:
                st.markdown(f"**{cat_name}**")
                for item in items:
                    st.write(f"{item[1]} {item[0]} *({item[2]})*")


if __name__ == "__main__":
    main()
