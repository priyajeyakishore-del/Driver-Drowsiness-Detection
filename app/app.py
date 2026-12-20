
import streamlit as st
from utils.model_loader import load_eye_model, load_mouth_model
import numpy as np
from utils.preprocessing import preprocess_webcam_crop
import cv2
import mediapipe as mp
from utils.face_detection import detect_face_regions

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide"
)

# -----------------------------------
# APPLICATION HEADER
# -----------------------------------

st.title("🚗 Driver Drowsiness Detection System")

st.markdown(
    """
    ### AI-Based Driver Fatigue Monitoring

    This application uses Deep Learning and Computer Vision
    to detect eye closure and yawning and estimate driver
    fatigue risk.
    """
)

st.divider()

# -----------------------------------
# SIDEBAR
# -----------------------------------

st.sidebar.title("Navigation")

selected_page = st.sidebar.radio(
    "Select a page",
    [
        "Home",
        "Live Detection",
        "Performance Analysis",
        "About Project"
    ]
)

# -----------------------------------
# HOME PAGE
# -----------------------------------

if selected_page == "Home":

    st.header("Welcome")

    st.write(
        """
        The system analyzes facial features using two
        trained MobileNetV2 models.

        - Eye Model: Detects Open and Closed eyes.
        - Mouth Model: Detects Yawning and No Yawning.
        - Decision Fusion: Combines both predictions
          to estimate fatigue stage.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Eye Model", "MobileNetV2")

    with col2:
        st.metric("Mouth Model", "MobileNetV2")

    with col3:
        st.metric("Eye Test Accuracy", "100%")

    # -----------------------------------
    # TRAINED MODEL STATUS
    # -----------------------------------

    st.subheader("Trained Model Status")

    try:
        eye_model = load_eye_model()
        mouth_model = load_mouth_model()

        st.success("Eye model loaded successfully!")
        st.success("Mouth model loaded successfully!")

        st.write("Eye model input shape:", eye_model.input_shape)
        st.write("Mouth model input shape:", mouth_model.input_shape)

    except Exception as e:
        st.error(f"Model loading failed: {e}")
        st.stop()

    st.info(
        "This is a research prototype and not a "
        "certified automotive safety system."
    )

    # -----------------------------------
    # WEBCAM CAPTURE
    # -----------------------------------

    st.subheader("Face Detection Test")

    camera_image = st.camera_input(
        "Capture your face using webcam"
    )

    if camera_image is not None:

        file_bytes = np.frombuffer(
            camera_image.getvalue(),
            np.uint8
        )

        frame = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if frame is None:

            st.error("Unable to read the captured image.")

        else:

            st.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                caption="Captured Webcam Image",
                width=500
            )

            # -----------------------------------
            # FACE DETECTION
            # -----------------------------------

            mp_face_mesh = mp.solutions.face_mesh

            with mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5
            ) as face_mesh:

                regions = detect_face_regions(
                    frame,
                    face_mesh
                )

            if regions is None:

                st.warning(
                    "No face detected. Please capture another image."
                )

            else:

                st.success("Face detected successfully!")

                # -----------------------------------
                # DISPLAY FACIAL CROPS
                # -----------------------------------

                st.subheader("Detected Facial Regions")

                col1, col2, col3 = st.columns(3)

                with col1:
                    if regions["left_eye"] is not None and regions["left_eye"].size > 0:
                        st.image(
                            cv2.cvtColor(
                                regions["left_eye"],
                                cv2.COLOR_BGR2RGB
                            ),
                            caption="Left Eye"
                        )
                    else:
                        st.warning("Left eye crop is empty.")

                with col2:
                    if regions["right_eye"] is not None and regions["right_eye"].size > 0:
                        st.image(
                            cv2.cvtColor(
                                regions["right_eye"],
                                cv2.COLOR_BGR2RGB
                            ),
                            caption="Right Eye"
                        )
                    else:
                        st.warning("Right eye crop is empty.")

                with col3:
                    if regions["mouth"] is not None and regions["mouth"].size > 0:
                        st.image(
                            cv2.cvtColor(
                                regions["mouth"],
                                cv2.COLOR_BGR2RGB
                            ),
                            caption="Mouth"
                        )
                    else:
                        st.warning("Mouth crop is empty.")

                # -----------------------------------
                # DISPLAY FULL FACE
                # -----------------------------------

                if "face" in regions and regions["face"] is not None:

                    if regions["face"].size > 0:

                        st.subheader("Full Face Crop")

                        st.image(
                            cv2.cvtColor(
                                regions["face"],
                                cv2.COLOR_BGR2RGB
                            ),
                            caption="Detected Face"
                        )

                # -----------------------------------
                # DRIVER FATIGUE PREDICTION
                # -----------------------------------

                st.divider()

                st.subheader("Driver Fatigue Prediction")

                try:

                    with st.spinner("Analyzing facial features..."):

                        # -----------------------------------
                        # EYE MODEL INPUT
                        # -----------------------------------

                        left_eye_input = preprocess_webcam_crop(
                            regions["left_eye"]
                        )

                        right_eye_input = preprocess_webcam_crop(
                            regions["right_eye"]
                        )

                        # -----------------------------------
                        # PREDICT BOTH EYES
                        # -----------------------------------

                        left_eye_probability = float(
                            eye_model.predict(
                                left_eye_input,
                                verbose=0
                            )[0][0]
                        )

                        right_eye_probability = float(
                            eye_model.predict(
                                right_eye_input,
                                verbose=0
                            )[0][0]
                        )

                        eye_probability = (
                            left_eye_probability +
                            right_eye_probability
                        ) / 2

                        # -----------------------------------
                        # MOUTH MODEL INPUT
                        # -----------------------------------

                        st.subheader("Mouth Model Input")

                        st.image(
                            cv2.cvtColor(
                                frame,
                                cv2.COLOR_BGR2RGB
                            ),
                            caption="Full Webcam Image Sent to Mouth Model",
                            width=500
                        )

                        st.write(
                            "Original webcam image shape:",
                            frame.shape
                        )

                        mouth_input = preprocess_webcam_crop(frame)

                        st.write(
                            "Processed mouth model input shape:",
                            mouth_input.shape
                        )

                        # -----------------------------------
                        # MOUTH PREDICTION
                        # -----------------------------------

                        mouth_probability = float(
                            mouth_model.predict(
                                mouth_input,
                                verbose=0
                            )[0][0]
                        )

                        # -----------------------------------
                        # CLASSIFICATION
                        # -----------------------------------

                        eye_prediction = (
                            "Open"
                            if eye_probability >= 0.50
                            else "Closed"
                        )

                        mouth_prediction = (
                            "yawn"
                            if mouth_probability >= 0.45
                            else "no_yawn"
                        )

                        # -----------------------------------
                        # DECISION FUSION
                        # -----------------------------------

                        if eye_prediction == "Closed":

                            fatigue_stage = "Severe Fatigue"

                        elif mouth_prediction == "yawn":

                            fatigue_stage = "Mild Fatigue"

                        else:

                            fatigue_stage = "Alert"

                    # -----------------------------------
                    # DISPLAY RESULTS
                    # -----------------------------------

                    st.success("Prediction completed!")

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric(
                            "Eye Prediction",
                            eye_prediction
                        )

                    with col2:
                        st.metric(
                            "Mouth Prediction",
                            mouth_prediction
                        )

                    with col3:
                        st.metric(
                            "Fatigue Stage",
                            fatigue_stage
                        )

                    st.subheader("Prediction Probabilities")

                    st.write(
                        "Left Eye - Open:",
                        f"{left_eye_probability:.4f}"
                    )

                    st.write(
                        "Right Eye - Open:",
                        f"{right_eye_probability:.4f}"
                    )

                    st.write(
                        "Average Eye - Open:",
                        f"{eye_probability:.4f}"
                    )

                    st.write(
                        "Mouth - Yawn:",
                        f"{mouth_probability:.4f}"
                    )

                    st.caption(
                        "The full-frame mouth input is still an experimental "
                        "test and has not yet been validated for webcam use."
                    )

                except Exception as e:

                    st.error(f"Prediction failed: {e}")

# -----------------------------------
# LIVE DETECTION PAGE
# -----------------------------------

elif selected_page == "Live Detection":

    st.header("Live Driver Monitoring")

    st.write(
        "Webcam-based continuous monitoring will be integrated "
        "in the next development stage."
    )

    st.info("Live detection is currently under development.")

# -----------------------------------
# PERFORMANCE ANALYSIS PAGE
# -----------------------------------

elif selected_page == "Performance Analysis":

    st.header("Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Eye Model Accuracy", "100%")

    with col2:
        st.metric("Mouth Model Accuracy", "89.91%")

    st.write("Model: MobileNetV2 Transfer Learning")

# -----------------------------------
# ABOUT PROJECT PAGE
# -----------------------------------

elif selected_page == "About Project":

    st.header("About the Project")

    st.write(
        """
        **Project Title:** Driver Drowsiness Detection
        using Eye Closure and Yawning Analysis with
        Deep Learning.

        **Technologies:**
        - Python
        - TensorFlow / Keras
        - MobileNetV2
        - MediaPipe
        - OpenCV
        - Streamlit
        """
    )

st.divider()

st.caption(
    "Driver Drowsiness Detection | Deep Learning Project"
)
