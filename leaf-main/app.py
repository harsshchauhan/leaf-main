from __future__ import annotations

from pathlib import Path

import streamlit as st

from leaf_disease.engine import predict_uploaded_file


st.set_page_config(
    page_title="Leaf Disease Detection",
    page_icon="L",
    layout="wide",
    initial_sidebar_state="collapsed",
)


ARTIFACTS_DIR = Path("artifacts")
REQUIRED_ARTIFACTS = [
    ARTIFACTS_DIR / "cnn_model.pt",
    ARTIFACTS_DIR / "class_names.json",
    ARTIFACTS_DIR / "model_metadata.json",
    ARTIFACTS_DIR / "few_shot_prototypes.pt",
]


def artifacts_ready() -> bool:
    return ARTIFACTS_DIR.exists() and all(path.exists() for path in REQUIRED_ARTIFACTS)


def classify_severity(predicted_label: str) -> tuple[str, str, str]:
    label = predicted_label.lower()
    if "healthy" in label:
        return ("Healthy", "#2f7d4f", "Leaf appears healthy and stable.")
    if any(term in label for term in ["blight", "rot", "spot", "scab", "mold"]):
        return ("High Attention", "#b45a2e", "Visible disease risk detected. Treatment is recommended.")
    if any(term in label for term in ["rust", "mildew"]):
        return ("Moderate Attention", "#9b7a1b", "Symptoms suggest disease presence. Monitor and treat promptly.")
    return ("Needs Review", "#5d6b7e", "Prediction is available, but manual inspection is still advised.")


def render_bullet_list(items: list[str]) -> str:
    bullet_items = "".join(f"<li>{item}</li>" for item in items)
    return f"<ul class='clean-list'>{bullet_items}</ul>"


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(245, 180, 66, 0.18), transparent 22%),
                radial-gradient(circle at 85% 12%, rgba(39, 110, 74, 0.22), transparent 26%),
                linear-gradient(180deg, #fbf6ea 0%, #edf4ea 45%, #f5efe3 100%);
            color: #173122;
        }
        section[data-testid="stSidebar"] {display: none !important;}
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1240px;
        }
        .hero {
            position: relative;
            overflow: hidden;
            padding: 2rem 2.2rem;
            border-radius: 28px;
            background:
                radial-gradient(circle at 78% 22%, rgba(255,255,255,0.16), transparent 18%),
                linear-gradient(135deg, #163826 0%, #2c6b44 48%, #c8972f 100%);
            color: #fff8ee;
            box-shadow: 0 22px 55px rgba(31, 69, 47, 0.24);
            margin-bottom: 1.2rem;
        }
        .hero::after {
            content: "";
            position: absolute;
            right: -80px;
            bottom: -90px;
            width: 280px;
            height: 280px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(255,255,255,0.16) 0%, rgba(255,255,255,0.02) 62%, transparent 72%);
        }
        .hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2.6rem;
            line-height: 1.07;
            max-width: 780px;
        }
        .hero p {
            margin: 0.35rem 0;
            font-size: 1.08rem;
            color: rgba(255, 248, 238, 0.90);
            max-width: 690px;
        }
        .hero-badge {
            display: inline-block;
            margin-bottom: 0.9rem;
            padding: 0.4rem 0.8rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.14);
            border: 1px solid rgba(255,255,255,0.18);
            font-size: 0.84rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }
        .hero-grid {
            display: grid;
            grid-template-columns: 1.2fr 0.8fr;
            gap: 1.2rem;
            align-items: center;
        }
        .hero-panel {
            background: rgba(255, 250, 241, 0.12);
            border: 1px solid rgba(255,255,255,0.15);
            border-radius: 22px;
            padding: 1rem 1.05rem;
            backdrop-filter: blur(4px);
        }
        .hero-panel h3 {
            margin: 0 0 0.6rem 0;
            font-size: 0.95rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: rgba(255,248,238,0.72);
        }
        .hero-panel p {
            margin: 0.2rem 0;
            font-size: 0.98rem;
        }
        .info-card {
            background: rgba(255, 252, 245, 0.84);
            border: 1px solid rgba(41, 84, 57, 0.08);
            border-radius: 22px;
            padding: 1.15rem 1.2rem;
            box-shadow: 0 18px 40px rgba(44, 63, 51, 0.08);
            min-height: 132px;
        }
        .card-title {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #6f836f;
            margin-bottom: 0.35rem;
        }
        .card-value {
            font-size: 1.7rem;
            font-weight: 700;
            color: #1f402d;
            margin-bottom: 0.2rem;
        }
        .card-text {
            font-size: 0.95rem;
            color: #4e6255;
        }
        .section-box {
            background: rgba(255, 253, 248, 0.84);
            border: 1px solid rgba(76, 110, 80, 0.10);
            border-radius: 22px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 16px 34px rgba(44, 63, 51, 0.06);
        }
        .feature-strip {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.9rem;
            margin: 1rem 0 1.2rem 0;
        }
        .feature-pill {
            border-radius: 18px;
            padding: 1rem 1rem;
            background: rgba(255, 250, 242, 0.72);
            border: 1px solid rgba(39, 78, 55, 0.08);
            box-shadow: 0 10px 24px rgba(42, 59, 48, 0.06);
        }
        .feature-pill strong {
            display: block;
            font-size: 1rem;
            color: #1d412d;
            margin-bottom: 0.2rem;
        }
        .feature-pill span {
            color: #5a705f;
            font-size: 0.92rem;
        }
        .upload-shell, .result-shell {
            background: linear-gradient(180deg, rgba(255, 253, 248, 0.92) 0%, rgba(251, 247, 239, 0.84) 100%);
            border: 1px solid rgba(49, 82, 58, 0.08);
            border-radius: 26px;
            padding: 1.2rem 1.25rem;
            box-shadow: 0 22px 44px rgba(52, 68, 56, 0.08);
        }
        .result-banner {
            padding: 1.05rem 1.1rem;
            border-radius: 20px;
            background:
                radial-gradient(circle at top right, rgba(255,255,255,0.14), transparent 24%),
                linear-gradient(135deg, #183726 0%, #2c6a45 62%, #7da04a 100%);
            color: #fff8ee;
            margin-bottom: 1.1rem;
            box-shadow: 0 16px 36px rgba(26, 62, 40, 0.18);
        }
        .result-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.9rem;
            margin: 0.8rem 0 1rem 0;
        }
        .facts-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.8rem;
            margin: 0.8rem 0 1rem 0;
        }
        .fact-card {
            border-radius: 20px;
            padding: 0.95rem 1rem;
            background: linear-gradient(180deg, rgba(255,255,255,0.82) 0%, rgba(249,246,239,0.76) 100%);
            border: 1px solid rgba(49, 82, 58, 0.07);
            box-shadow: 0 14px 28px rgba(49, 70, 58, 0.05);
        }
        .fact-card h4 {
            margin: 0 0 0.3rem 0;
            font-size: 0.82rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #6b7c6f;
        }
        .fact-card div {
            font-size: 1.12rem;
            font-weight: 700;
            color: #1d412d;
            line-height: 1.35;
        }
        .severity-card, .insight-card {
            border-radius: 20px;
            padding: 1rem 1rem 1.05rem 1rem;
            background: linear-gradient(180deg, rgba(255,255,255,0.84) 0%, rgba(248,244,236,0.80) 100%);
            border: 1px solid rgba(49, 82, 58, 0.07);
            box-shadow: 0 12px 28px rgba(49, 70, 58, 0.05);
        }
        .severity-card h4, .insight-card h4 {
            margin: 0 0 0.35rem 0;
            font-size: 0.84rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #6b7c6f;
        }
        .severity-badge {
            display: inline-block;
            padding: 0.38rem 0.8rem;
            border-radius: 999px;
            font-weight: 700;
            color: white;
            margin-bottom: 0.4rem;
        }
        .timeline {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.9rem;
            margin-top: 0.8rem;
        }
        .timeline-step {
            border-radius: 18px;
            padding: 0.95rem 1rem;
            background: rgba(255,255,255,0.74);
            border: 1px solid rgba(39, 78, 55, 0.08);
        }
        .timeline-step strong {
            display: block;
            font-size: 0.95rem;
            color: #214a33;
            margin-bottom: 0.35rem;
        }
        .timeline-step span {
            color: #607563;
            font-size: 0.9rem;
        }
        .result-banner h3 {
            margin: 0;
            font-size: 1.5rem;
        }
        .result-banner p {
            margin: 0.3rem 0 0 0;
            color: rgba(255,248,238,0.88);
        }
        .mini-note {
            color: #58705e;
            font-size: 0.95rem;
            margin-top: 0.25rem;
        }
        .treatment-card {
            position: relative;
            overflow: hidden;
            background: linear-gradient(180deg, rgba(255,255,255,0.90) 0%, rgba(248,244,236,0.86) 100%);
            border: 1px solid rgba(49, 82, 58, 0.06);
            border-radius: 22px;
            padding: 1rem 1rem 0.5rem 1rem;
            min-height: 100%;
            box-shadow: 0 16px 34px rgba(49, 70, 58, 0.06);
        }
        .treatment-card::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #20482f 0%, #9d7a2c 100%);
        }
        .treatment-card h4 {
            margin: 0.25rem 0 0.75rem 0;
            font-size: 0.95rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #1d412d;
        }
        .clean-list {
            margin: 0.2rem 0 0.2rem 0;
            padding-left: 1.1rem;
        }
        .clean-list li {
            margin-bottom: 0.55rem;
            color: #294536;
            line-height: 1.55;
        }
        .section-kicker {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #867455;
            margin-bottom: 0.25rem;
        }
        @media (max-width: 900px) {
            .hero-grid {
                grid-template-columns: 1fr;
            }
            .hero h1 {
                font-size: 2rem;
            }
            .feature-strip, .timeline, .result-grid, .facts-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-grid">
                <div>
                    <div class="hero-badge">AI Plant Care Studio</div>
                    <h1>Leaf Disease Detection and Treatment Recommendation System</h1>
                    <p>Detect plant disease from a single uploaded image using CNN classification fused with few-shot prototype matching.</p>
                    <p>Built for a polished college-project demo with diagnosis, confidence tracking, and treatment guidance in one place.</p>
                </div>
                <div class="hero-panel">
                    <h3>Live Project Status</h3>
                    <p><strong>Model:</strong> {"Ready for prediction" if artifacts_ready() else "Training artifacts missing"}</p>
                    <p><strong>Pipeline:</strong> Deep Learning + CNN + Few-Shot Learning</p>
                    <p><strong>Experience:</strong> Upload leaf, inspect result, present solution.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_cards() -> None:
    ready = artifacts_ready()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="card-title">Model Status</div>
                <div class="card-value">{"Ready" if ready else "Pending"}</div>
                <div class="card-text">Artifacts folder is {"available" if ready else "missing required files"}.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
                <div class="card-title">Detection Engine</div>
                <div class="card-value">CNN + FSL</div>
                <div class="card-text">Supervised CNN prediction blended with few-shot prototype similarity.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="info-card">
                <div class="card-title">Output</div>
                <div class="card-value">Diagnosis</div>
                <div class="card-text">Disease label, confidence, top matches, and treatment recommendations.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_feature_strip() -> None:
    st.markdown(
        """
        <div class="feature-strip">
            <div class="feature-pill">
                <strong>Image Diagnosis</strong>
                <span>Upload leaf photos directly for prediction.</span>
            </div>
            <div class="feature-pill">
                <strong>CNN + Few-Shot</strong>
                <span>Hybrid inference for stronger class matching.</span>
            </div>
            <div class="feature-pill">
                <strong>Treatment Advice</strong>
                <span>Get disease summary and action suggestions.</span>
            </div>
            <div class="feature-pill">
                <strong>Presentation Ready</strong>
                <span>Built to look clean in project demos and viva.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_artifacts() -> None:
    st.error("Model artifacts are missing, so prediction cannot start yet.")
    st.markdown(
        """
        Use this command after preparing the dataset:

        ```bash
        .\.python\python.exe train.py --data-dir dataset --epochs 30 --batch-size 32 --backbone efficientnet_b0
        ```

        Required files inside `artifacts/`:
        - `cnn_model.pt`
        - `class_names.json`
        - `model_metadata.json`
        - `few_shot_prototypes.pt`
        """
    )


def render_about_tab() -> None:
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(
            """
            <div class="section-box">
                <strong>Project Workflow</strong><br><br>
                1. Train a CNN model on labeled leaf images.<br>
                2. Build few-shot class prototypes from support samples.<br>
                3. Upload a new leaf image in the GUI.<br>
                4. Blend CNN and few-shot scores for final prediction.<br>
                5. Show disease summary and treatment recommendations.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="section-box">
                <strong>Tech Stack</strong><br><br>
                PyTorch for deep learning, a custom CNN encoder for disease classification,
                prototype-based few-shot learning for support matching, and Streamlit for the
                final interactive demo interface.
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("")
    st.markdown(
        """
        <div class="section-box">
            <strong>Best Dataset Choice</strong><br><br>
            Use PlantVillage or a similarly structured plant leaf dataset with class-wise folders inside
            `dataset/train` and `dataset/val`. This project is already prepared for that format.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("")
    st.markdown(
        """
        <div class="timeline">
            <div class="timeline-step">
                <strong>1. Collect</strong>
                <span>Organize disease classes in train and validation folders.</span>
            </div>
            <div class="timeline-step">
                <strong>2. Train</strong>
                <span>CNN learns visual disease patterns from labeled images.</span>
            </div>
            <div class="timeline-step">
                <strong>3. Compare</strong>
                <span>Few-shot prototype matching adds support-based similarity.</span>
            </div>
            <div class="timeline-step">
                <strong>4. Recommend</strong>
                <span>The app shows diagnosis, confidence, and treatment advice.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_tab() -> None:
    st.markdown("### Diagnosis Console")
    st.markdown("<div class='mini-note'>Upload a crop leaf image to generate a disease diagnosis and treatment advice.</div>", unsafe_allow_html=True)
    st.markdown("")

    if not artifacts_ready():
        render_missing_artifacts()
        return

    left, right = st.columns([1.05, 1], gap="large")
    uploaded_file = None
    result = None

    with left:
        st.markdown("<div class='upload-shell'>", unsafe_allow_html=True)
        st.markdown("### Upload Leaf Image")
        user_leaf_name = st.text_input(
            "Enter leaf / crop name",
            placeholder="Example: Tomato, Apple, Potato, Mango",
            help="This field is user-provided and will be shown in the diagnosis result.",
        )
        uploaded_file = st.file_uploader(
            "Drop or browse your image",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            help="Supported formats: JPG, JPEG, PNG",
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded sample", use_container_width=True)
        else:
            st.info("Choose a clear front-facing leaf photo to start the diagnosis.")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='result-shell'>", unsafe_allow_html=True)
        st.markdown("### Diagnosis Result")
        if uploaded_file is None:
            st.markdown(
                """
                <div class="section-box">
                    <strong>What you will see here</strong><br><br>
                    Disease name, confidence score, top matching classes, and practical treatment recommendations.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)
            return

        with st.spinner("Analyzing image and generating recommendations..."):
            result = predict_uploaded_file(
                file_bytes=uploaded_file.getvalue(),
                artifacts_dir=ARTIFACTS_DIR,
                suffix=Path(uploaded_file.name).suffix or ".jpg",
            )

        confidence = float(result["confidence"])
        severity_label, severity_color, severity_message = classify_severity(result["predicted_label"])
        display_leaf_name = user_leaf_name.strip() if user_leaf_name.strip() else result["plant_name"]
        if result.get("low_confidence_message"):
            st.warning(result["low_confidence_message"])
        st.markdown(
            f"""
            <div class="result-banner">
                <h3>{result['predicted_label']}</h3>
                <p>Predicted disease class generated from the uploaded leaf image.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="facts-grid">
                <div class="fact-card">
                    <h4>Leaf Name</h4>
                    <div>{display_leaf_name}</div>
                </div>
                <div class="fact-card">
                    <h4>Disease Name</h4>
                    <div>{result["disease_name"]}</div>
                </div>
                <div class="fact-card">
                    <h4>Confidence</h4>
                    <div>{confidence * 100:.2f}%</div>
                </div>
                <div class="fact-card">
                    <h4>Top Match</h4>
                    <div>{result["top_predictions_pretty"][0][0]}</div>
                </div>
            </div>
            <div class="result-grid">
                <div class="severity-card">
                    <h4>Severity Signal</h4>
                    <div class="severity-badge" style="background:{severity_color};">{severity_label}</div>
                    <div>{severity_message}</div>
                </div>
                <div class="insight-card">
                    <h4>Model Insight</h4>
                    <div>This result blends CNN confidence with few-shot prototype similarity for final prediction scoring.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Top Predictions")
        for label, score in result["top_predictions_pretty"]:
            st.progress(min(max(float(score), 0.0), 1.0), text=f"{label}: {float(score) * 100:.2f}%")

        recommendations = result["recommendations"]
        st.subheader("Disease Summary")
        st.write(f"- {recommendations['summary']}")
        if result.get("gradcam_path"):
            st.subheader("Grad-CAM Highlight")
            st.image(
                result["gradcam_path"],
                caption="Highlighted disease regions used by the model",
                use_container_width=True,
            )
        with st.expander("Raw calibrated softmax"):
            for label, score in result.get("raw_softmax_top3", []):
                st.write(f"{label}: {float(score) * 100:.2f}%")
        st.markdown("</div>", unsafe_allow_html=True)

    if result is not None:
        recommendations = result["recommendations"]
        st.markdown("")
        st.markdown("<div class='section-kicker'>Care Guide</div>", unsafe_allow_html=True)
        st.markdown("## Treatment Plan")
        st.markdown("<div class='mini-note'>Refined care suggestions arranged in a premium report style below the uploaded leaf image.</div>", unsafe_allow_html=True)
        t1, t2, t3 = st.columns(3, gap="large")
        with t1:
            st.markdown(
                f"<div class='treatment-card'><h4>Physical Solution</h4>{render_bullet_list(recommendations['physical'])}</div>",
                unsafe_allow_html=True,
            )
        with t2:
            st.markdown(
                f"<div class='treatment-card'><h4>Chemical Solution</h4>{render_bullet_list(recommendations['chemical'])}</div>",
                unsafe_allow_html=True,
            )
        with t3:
            st.markdown(
                f"<div class='treatment-card'><h4>Homemade Solution</h4>{render_bullet_list(recommendations['homemade'])}</div>",
                unsafe_allow_html=True,
            )


def main() -> None:
    inject_styles()
    render_header()
    render_status_cards()
    render_feature_strip()

    prediction_tab, about_tab = st.tabs(["Diagnosis Console", "Project Overview"])

    with prediction_tab:
        render_prediction_tab()

    with about_tab:
        render_about_tab()


if __name__ == "__main__":
    main()
