"""VisionAccess • local Streamlit entry point."""
from base64 import b64encode
from pathlib import Path

import streamlit as st

from recognition import recognize
from processing import FORMATS, MATRICES, apply_kmeans, load_image, png_bytes, simulate_color_blindness

st.set_page_config(
    page_title="VisionAccess",
    page_icon=(Path(__file__).parent / "assets/favicon.svg").read_text(encoding="utf-8"),
    layout="wide",
)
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


def select_page():
    if st.session_state.va_menu == "Image Analysis":
        navigate("analysis")


def show_home():
    assets = Path(__file__).parent / "assets"
    st.html(assets / "home.css")
    with st.container(key="va_home", gap=None):
        with st.container(key="va_nav", horizontal=True, vertical_alignment="center"):
            st.html('<div class="va-brand">Vision<span>Access</span></div>')
            st.html('<a class="va-current" href="./" target="_self" aria-current="page">Home</a>',
                    width="content")
            st.pills("Navigation", ["Image Analysis"],
                     key="va_menu", on_change=select_page, label_visibility="collapsed")

        with st.container(key="va_hero"):
            copy, art = st.columns([56, 44], vertical_alignment="center")
            with copy:
                st.html("""<section class="va-copy">
                    <h1>Explore Colors.<br>Improve Accessibility.</h1>
                    <p>Understand how images may appear under different color-vision
                    conditions and explore AI-powered hidden number recognition.</p>
                </section>""")
                st.button("Get Started", type="primary", key="va_start",
                          on_click=navigate, args=("analysis",))
            with art:
                illustration = b64encode((assets / "studio.svg").read_bytes()).decode("ascii")
                st.html(f'<img class="va-art" src="data:image/svg+xml;base64,{illustration}" '
                        'alt="Laptop displaying an eye symbol beside two books">')

        st.html("""<section class="va-cards">
            <article>
                <div class="va-swatches" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
                <h2>Color-Vision Simulation</h2>
                <p>Explore four different color-vision simulations.</p>
            </article>
            <article>
                <div class="va-dots" aria-hidden="true"></div>
                <h2>Hidden Number Detection</h2>
                <p>Find a single digit in a colored-dot pattern using a CNN.</p>
            </article>
        </section>""")


def show_number_results(image):
    prediction = st.session_state.get("prediction")
    rejected = "result" in st.session_state and prediction is None
    if rejected:
        with st.container(key="digit_pair"):
            original, mask = st.columns(2)
    else:
        original, mask, output = st.columns(3)
    with original.container(key="digit_original", height=270, vertical_alignment="center"):
        st.image(image, caption="Original Image", width="stretch")
    if "result" not in st.session_state:
        return
    enhanced = st.session_state.result
    with mask.container(key="digit_mask", height=270, vertical_alignment="center"):
        if enhanced is None:
            st.write("No distinct color groups found. Try a clearer colored-dot image.")
        else:
            st.image(enhanced, caption="Enhanced Image", width="stretch")
    if rejected:
        # Announce rejection without reserving a third result card.
        with st.container(key="digit_status"):
            st.write("Number not confidently recognized.")
    else:
        with output.container(key="digit_result", height=270, vertical_alignment="center", gap=None):
            digit, score = prediction
            score_text = "≥99.9%" if score >= .999 else f"{score:.1%}"
            # Announce the label and value together, even when displayed on separate lines.
            st.header(f"AI Detected Number: {digit}", anchor=False)
            st.html(f"""<div aria-hidden="true">
                <div class="digit-title">AI Detected Number</div>
                <strong class="digit-value">{digit}</strong>
            </div>""")
            st.write(f"Model Score: {score_text}")
    if enhanced is not None:
        with st.container(key="digit_download", horizontal_alignment="center"):
            st.download_button("Download enhanced image", png_bytes(enhanced),
                               "visionaccess-enhanced.png", "image/png",
                               on_click="ignore", type="primary")


if st.session_state.get("page", "home") == "home":
    show_home()
else:
    assets = Path(__file__).parent / "assets"
    st.html(assets / "analysis.css")
    with st.container(key="analysis_nav", horizontal=True, vertical_alignment="center"):
        st.html('<div class="analysis-brand">Vision<span>Access</span></div>')
        st.button("Home", key="analysis_home", type="tertiary", on_click=navigate, args=("home",))
        st.html('<a class="analysis-current" href="#image-analysis" aria-current="page">'
                'Image Analysis</a>', width="content")

    with st.container(key="analysis_panel"):
        st.html("""<div class="analysis-intro">
            <h1 id="image-analysis">Image Analysis</h1>
            <p>Choose a feature to analyze your image.</p>
        </div>""")
        mode = st.segmented_control("Choose a feature", [SIM, DOTS], default=SIM,
                                    width="stretch", key="feature", on_change=choose_feature,
                                    label_visibility="collapsed")
        st.session_state.active_feature = mode
        simulation = mode == SIM
        upload_key = "simulation_upload" if simulation else "number_upload"
        has_file = st.session_state.get(upload_key) is not None
        with st.container(key="upload_selected" if has_file else "upload_empty"):
            upload = st.file_uploader(
                "Upload Image", type=list(FORMATS), on_change=clear_result,
                key=upload_key,
                help="Processed locally. Up to 8 MB and 12 megapixels. GIFs use the first frame. "
                     "Transparency appears white. Simulations are approximate and non-diagnostic.",
            )
        condition = (st.selectbox("Vision Condition", list(MATRICES), on_change=clear_result,
                                  key="vision_condition") if simulation else None)
        image = None
        if upload is not None:
            try:
                image = load_image(upload.getvalue(), upload.name)
            except ValueError as error:
                st.error(str(error))
        with st.container(key="analysis_action", horizontal_alignment="center"):
            run = st.button("Generate" if simulation else "Detect Number", type="primary",
                            disabled=image is None, width=184)
        if run:
            st.session_state.result = (simulate_color_blindness(image, condition)
                                       if simulation else apply_kmeans(image))
            if not simulation and st.session_state.result is not None:
                try:
                    st.session_state.prediction = recognize(st.session_state.result)
                except (OSError, ValueError, KeyError):
                    st.session_state.prediction = None
                    st.warning("CNN unavailable. You can still download the enhanced image.")
        if image is not None and not simulation:
            show_number_results(image)
        elif image is not None:
            left, right = st.columns(2)
            left.image(image, caption="Original Image", width="stretch")
            if simulation and "result" in st.session_state:
                result = st.session_state.result
                right.image(result, caption=condition, width="stretch")
                with st.container(key="simulation_download", horizontal_alignment="center"):
                    st.download_button("Download simulation", png_bytes(result),
                                       f"visionaccess-{condition}.png", "image/png",
                                       on_click="ignore", type="primary")
