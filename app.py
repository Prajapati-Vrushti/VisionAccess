"""VisionAccess • local Streamlit entry point."""
import streamlit as st

from recognition import recognize
from processing import MATRICES, apply_kmeans, load_image, png_bytes, simulate_color_blindness

st.set_page_config(page_title="VisionAccess", layout="wide")
SIM = "Color-Vision Simulation"
DOTS = "Hidden Number Detection"


def clear_result():
    st.session_state.pop("result", None)
    st.session_state.pop("prediction", None)


def choose_feature():
    # Older Streamlit versions allow deselecting the active segment.
    if st.session_state.feature is None:
        st.session_state.feature = st.session_state.active_feature
    else:
        clear_result()


def navigate(page):
    clear_result()
    st.session_state.page = page


st.markdown("""
<style>
.block-container {max-width: 1060px; padding: 3.8rem 1.5rem 2rem}
.brand {font-size:1.35rem;font-weight:750;letter-spacing:-.045em}
.brand span {color:#6741b8}
.hero {padding:clamp(2rem,7vh,5rem) 0 2rem}
.hero h1 {font-size:clamp(2.45rem,5vw,4.2rem);letter-spacing:-.055em;
 line-height:1.07;padding:0 0 1.25rem}
.hero h1 span {color:#6741b8}
.hero p {max-width:630px;color:#514d64;font-size:1.12rem}
.feature {border:1px solid #e1dcef;border-radius:18px;padding:1.4rem;background:#faf9fe;
 min-height:195px}
.feature h2 {font-size:1.24rem;letter-spacing:-.025em;padding:.9rem 0 .35rem}
.feature p {color:#514d64;margin:0}
.swatch {display:flex;gap:5px;height:32px;align-items:center}
.swatch i {display:block;width:23px;height:28px;border-radius:6px}
.dots {width:80px;height:32px;background:radial-gradient(circle,#6947b9 3px,
 transparent 3.5px) 0 0/13px 11px}
button[data-testid="stBaseButton-primary"] {font-weight:600}
</style>
""", unsafe_allow_html=True)
home = st.session_state.get("page", "home") == "home"
brand, nav = st.columns([4, 1])
brand.markdown('<div class="brand">Vision<span>Access</span></div>', unsafe_allow_html=True)
if home:
    st.markdown("""<section class="hero"><h1>Explore Colors.<br>
    <span>Improve Accessibility.</span></h1>
    <p>Understand how images may appear under different color-vision conditions
    and explore AI-powered hidden number recognition.</p></section>""", unsafe_allow_html=True)
    left, right = st.columns(2)
    left.markdown(f"""<section class="feature"><div class="swatch" aria-hidden="true">
    <i style="background:#6645af"></i><i style="background:#9679d2"></i>
    <i style="background:#e58c71"></i><i style="background:#43877b"></i></div>
    <h2>{SIM}</h2><p>Explore four different color-vision simulations.</p></section>""",
                  unsafe_allow_html=True)
    right.markdown(f"""<section class="feature"><div class="dots" aria-hidden="true"></div>
    <h2>{DOTS}</h2><p>Find a single digit in a colored-dot pattern using a CNN.</p></section>""", unsafe_allow_html=True)
    st.caption("Single-digit CNN trained on synthetic patterns · For educational use only")
    st.button("Get Started", type="primary", on_click=navigate, args=("analysis",))
else:
    nav.button("Home", on_click=navigate, args=("home",))
    st.title("Image Analysis")
    mode = st.segmented_control("Choose a feature", [SIM, DOTS], default=SIM,
                                width="stretch", key="feature", on_change=choose_feature)
    st.session_state.active_feature = mode
    simulation = mode == SIM
    if simulation:
        st.write("Compare an image with an approximate simulation. This is not a medical diagnosis.")
    else:
        st.write("Upload a colored-dot pattern containing one digit (0–9).")
        st.info("The CNN learned from synthetic images. Real plates may give incorrect results. "
                "Model scores can be high even for wrong answers.")
    upload = st.file_uploader("Upload image" if simulation else "Upload colored-dot image",
                              type=["jpg", "jpeg", "png"], on_change=clear_result,
                              help="Still images up to 12 megapixels. Transparency appears white.")
    st.caption("Processed locally in memory · No cloud uploads · Preview limited to 1,280 px")
    condition = st.selectbox("Vision condition", list(MATRICES), on_change=clear_result) if simulation else None
    image = None
    if upload is not None:
        try:
            image = load_image(upload.getvalue(), upload.name)
        except ValueError as error:
            st.error(str(error))
    if st.button("Generate" if simulation else "Detect Number", type="primary", disabled=image is None):
        st.session_state.result = (simulate_color_blindness(image, condition)
                                   if simulation else apply_kmeans(image))
        if not simulation and st.session_state.result is not None:
            try:
                st.session_state.prediction = recognize(st.session_state.result)
            except (OSError, ValueError, KeyError):
                st.session_state.prediction = None
                st.warning("CNN unavailable. You can still download the enhanced image.")
    if image is not None:
        left, right = st.columns(2)
        if not simulation and "result" in st.session_state:
            left.write("Original colored-dot image")
        left.image(image, caption="Original", width="stretch")
        if "result" in st.session_state:
            result = st.session_state.result
            if not simulation:
                prediction = st.session_state.get("prediction")
                if prediction is None:
                    right.write("Number not confidently recognized.")
                else:
                    digit, score = prediction
                    score_text = "≥99.9%" if score >= .999 else f"{score:.1%}"
                    right.write(f"**Predicted digit: {digit}** · Model score {score_text}")
            if result is None:
                right.warning("No distinct color groups found. Try a clearer colored-dot image.")
            else:
                right.image(result, caption=condition or "Enhanced color mask", width="stretch")
                right.download_button("Download simulation" if simulation else "Download enhanced image",
                                      png_bytes(result), f"visionaccess-{condition or 'enhanced'}.png",
                                      "image/png", on_click="ignore")
