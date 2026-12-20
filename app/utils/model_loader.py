import streamlit as st
import tensorflow as tf
from pathlib import Path

# Project directories
PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_DIR / "models"

# Model paths
EYE_MODEL_PATH = MODEL_DIR / "mobilenetv2_eye.keras"

# Original full-face mouth model
MOUTH_MODEL_PATH = MODEL_DIR / "mobilenetv2_mouth.keras"

# New mouth-only model
MOUTH_ONLY_MODEL_PATH = (
    MODEL_DIR / "mouth_only" / "mobilenetv2_mouth_only.keras"
)


@st.cache_resource
def load_eye_model():

    if not EYE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Eye model not found: {EYE_MODEL_PATH}"
        )

    model = tf.keras.models.load_model(EYE_MODEL_PATH)

    return model


@st.cache_resource
def load_mouth_model():

    if not MOUTH_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Mouth model not found: {MOUTH_MODEL_PATH}"
        )

    model = tf.keras.models.load_model(MOUTH_MODEL_PATH)

    return model


@st.cache_resource
def load_mouth_only_model():

    if not MOUTH_ONLY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Mouth-only model not found: {MOUTH_ONLY_MODEL_PATH}"
        )

    model = tf.keras.models.load_model(MOUTH_ONLY_MODEL_PATH)

    return model
