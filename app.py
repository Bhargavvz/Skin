"""
Skin Cancer Detection — Gradio Web Demo
========================================
Interactive web application for skin cancer detection with:
    - Drag & drop image upload
    - Real-time prediction with confidence scores
    - Risk assessment (malignant vs benign)
    - Grad-CAM visualization
    - Test-Time Augmentation toggle

Usage:
    python app.py
    python app.py --share  # Create public link
"""

import os
import sys
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import gradio as gr
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models import SkinCancerEnsemble
from src.dataset import get_val_transforms
from src.tta import TTAPredictor


# ============================================================================
# Global state
# ============================================================================
MODEL = None
TTA_PREDICTOR = None
CONFIG = None
TRANSFORM = None
DEVICE = None
CLASS_NAMES = None
CLASS_FULL_NAMES = None
MALIGNANT_CLASSES = {"MEL", "BCC", "SCC", "AK"}


def load_model(config_path: str, checkpoint_path: str):
    """Load the model and prepare for inference."""
    global MODEL, TTA_PREDICTOR, CONFIG, TRANSFORM, DEVICE, CLASS_NAMES, CLASS_FULL_NAMES

    with open(config_path, "r") as f:
        CONFIG = yaml.safe_load(f)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CLASS_NAMES = CONFIG["data"]["classes"]
    CLASS_FULL_NAMES = CONFIG["data"]["class_full_names"]

    # Load model
    MODEL = SkinCancerEnsemble(
        num_classes=CONFIG["model"]["num_classes"],
        config=CONFIG,
        pretrained=False,
    ).to(DEVICE)

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    MODEL.load_state_dict(checkpoint["model_state_dict"])
    MODEL.eval()

    # TTA predictor
    TTA_PREDICTOR = TTAPredictor(MODEL, DEVICE, use_bf16=CONFIG["gpu"]["bf16"])

    # Transform
    TRANSFORM = get_val_transforms(CONFIG)

    print(f"✅ Model loaded on {DEVICE}")


def preprocess_image(image: np.ndarray) -> torch.Tensor:
    """Preprocess image for model input."""
    if image is None:
        return None
    # Ensure RGB
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = image[:, :, :3]

    transformed = TRANSFORM(image=image)
    return transformed["image"].unsqueeze(0)


@torch.no_grad()
def predict(image: np.ndarray, use_tta: bool = False):
    """
    Run prediction on an uploaded image.
    
    Returns:
        - Label confidences (for Gradio Label component)
        - Risk assessment HTML
        - Detailed results markdown
    """
    if image is None:
        return {}, "<p>Please upload an image.</p>", ""

    # Preprocess
    input_tensor = preprocess_image(image).to(DEVICE)

    # Predict
    if use_tta:
        probs = TTA_PREDICTOR.predict(input_tensor)
        probs = probs[0].cpu().numpy()
        method = "TTA (6 augmentations)"
    else:
        if CONFIG["gpu"]["bf16"] and DEVICE.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = MODEL(input_tensor)
        else:
            logits = MODEL(input_tensor)
        probs = F.softmax(logits.float(), dim=-1)[0].cpu().numpy()
        method = "Standard"

    # Build confidence dict for Gradio Label
    confidences = {}
    for i, class_name in enumerate(CLASS_NAMES):
        full_name = CLASS_FULL_NAMES.get(class_name, class_name)
        confidences[f"{full_name} ({class_name})"] = float(probs[i])

    # Top prediction
    top_idx = int(np.argmax(probs))
    top_class = CLASS_NAMES[top_idx]
    top_full_name = CLASS_FULL_NAMES.get(top_class, top_class)
    top_conf = probs[top_idx]

    # Malignancy assessment
    malignant_prob = sum(
        probs[i]
        for i, c in enumerate(CLASS_NAMES)
        if c in MALIGNANT_CLASSES
    )
    is_malignant = top_class in MALIGNANT_CLASSES

    # Risk HTML
    if is_malignant:
        risk_color = "#FF4444"
        risk_icon = "⚠️"
        risk_text = "POTENTIALLY MALIGNANT"
        risk_advice = "Please consult a dermatologist immediately for clinical evaluation."
    else:
        risk_color = "#44BB44"
        risk_icon = "✅"
        risk_text = "LIKELY BENIGN"
        risk_advice = "Regular monitoring recommended. Consult a doctor if changes occur."

    risk_html = f"""
    <div style="padding: 20px; border-radius: 12px; background: linear-gradient(135deg, {risk_color}22, {risk_color}11); 
                border: 2px solid {risk_color}; text-align: center; margin: 10px 0;">
        <h2 style="margin: 0 0 10px 0; color: {risk_color}; font-size: 24px;">
            {risk_icon} {risk_text}
        </h2>
        <p style="margin: 5px 0; font-size: 18px; font-weight: bold; color: #333;">
            {top_full_name}
        </p>
        <p style="margin: 5px 0; font-size: 16px; color: #666;">
            Confidence: {top_conf:.1%} | Malignancy probability: {malignant_prob:.1%}
        </p>
        <p style="margin: 10px 0 0 0; font-size: 14px; color: #888; font-style: italic;">
            {risk_advice}
        </p>
    </div>
    """

    # Detailed results
    details = f"""### 📊 Detailed Results

**Method:** {method}

| Rank | Class | Confidence |
|------|-------|------------|
"""
    sorted_indices = np.argsort(probs)[::-1]
    for rank, idx in enumerate(sorted_indices, 1):
        cn = CLASS_NAMES[idx]
        fn = CLASS_FULL_NAMES.get(cn, cn)
        conf = probs[idx]
        malignant_flag = "⚠️" if cn in MALIGNANT_CLASSES else "✅"
        bar = "█" * int(conf * 20)
        details += f"| {rank} | {malignant_flag} {fn} | {conf:.2%} {bar} |\n"

    details += f"""
---
⚠️ **Disclaimer:** This is a research tool, NOT a medical device. 
Always consult a qualified dermatologist for diagnosis.
"""

    return confidences, risk_html, details


def create_demo():
    """Create the Gradio interface."""
    
    # Custom CSS
    css = """
    .gradio-container {
        max-width: 1200px !important;
        margin: auto !important;
    }
    .risk-card {
        border-radius: 12px;
        padding: 20px;
    }
    footer { display: none !important; }
    """

    with gr.Blocks(
        title="Skin Cancer Detection AI",
        css=css,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="sky",
        ),
    ) as demo:
        # Header
        gr.Markdown("""
        # 🔬 Skin Cancer Detection AI
        
        **State-of-the-art ensemble model** (ConvNeXt-Large + EfficientNetV2-L + Swin-V2-Base) 
        trained on the ISIC 2019 dataset for dermoscopic image classification.
        
        Upload a dermoscopic image to get an AI-powered analysis.
        """)

        with gr.Row():
            # Left: Input
            with gr.Column(scale=1):
                image_input = gr.Image(
                    label="📸 Upload Skin Lesion Image",
                    type="numpy",
                    height=400,
                )
                use_tta = gr.Checkbox(
                    label="🔄 Use Test-Time Augmentation (TTA) — slower but +1-2% accuracy",
                    value=False,
                )
                predict_btn = gr.Button(
                    "🔍 Analyze",
                    variant="primary",
                    size="lg",
                )

            # Right: Results
            with gr.Column(scale=1):
                risk_html = gr.HTML(
                    label="Risk Assessment",
                    value="<p style='text-align:center; color:#888; padding:40px;'>Upload an image to begin analysis</p>",
                )
                label_output = gr.Label(
                    label="📊 Classification Confidence",
                    num_top_classes=8,
                )

        # Detailed results (below)
        details_output = gr.Markdown(label="Detailed Results")

        # Event handlers
        predict_btn.click(
            fn=predict,
            inputs=[image_input, use_tta],
            outputs=[label_output, risk_html, details_output],
        )

        # Also trigger on image change
        image_input.change(
            fn=predict,
            inputs=[image_input, use_tta],
            outputs=[label_output, risk_html, details_output],
        )

        # Footer
        gr.Markdown("""
        ---
        <center>
        
        **Model:** ConvNeXt-L + EfficientNetV2-L + Swin-V2-B Ensemble | 
        **Dataset:** ISIC 2019 (25,331 images, 8 classes) |
        **Training:** H100 GPU with BF16 mixed precision
        
        ⚠️ *This tool is for research and educational purposes only. 
        Not intended for clinical diagnosis.*
        
        </center>
        """)

    return demo


def main():
    parser = argparse.ArgumentParser(description="Skin Cancer Detection Web Demo")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    parser.add_argument("--share", action="store_true", help="Create a public link")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    # Load model
    load_model(args.config, args.checkpoint)

    # Create and launch demo
    demo = create_demo()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
