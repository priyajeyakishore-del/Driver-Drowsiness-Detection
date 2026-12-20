import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

# Facial landmark indices
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

MOUTH = [
    61, 146, 91, 181, 84, 17,
    314, 405, 321, 375, 291, 308
]



def extract_region(
    frame,
    landmarks,
    indices,
    margin_x=0.5,
    margin_y=0.8,
    min_vertical_padding_ratio=0.3
):
    height, width = frame.shape[:2]

    points = [
        (
            int(landmarks[i].x * width),
            int(landmarks[i].y * height)
        )
        for i in indices
    ]

    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]

    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)

    box_width = x_max - x_min
    box_height = y_max - y_min

    # Expand the crop to include the complete facial region
    pad_x = int(box_width * margin_x)

    pad_y = int(max(
        box_height * margin_y,
        box_width * min_vertical_padding_ratio
    ))

    x_min = max(0, x_min - pad_x)
    x_max = min(width, x_max + pad_x)

    y_min = max(0, y_min - pad_y)
    y_max = min(height, y_max + pad_y)

    return frame[y_min:y_max, x_min:x_max]


def detect_face_regions(frame, face_mesh):

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = face_mesh.process(rgb_frame)

    if not results.multi_face_landmarks:
        return None

    landmarks = results.multi_face_landmarks[0].landmark
    # Extract the complete face region
    face = extract_region(
        frame,
        landmarks,
        list(range(len(landmarks))),
        margin_x=0.20,
        margin_y=0.20,
        min_vertical_padding_ratio=0.0
    )
    # Left eye - larger crop
    left_eye = extract_region(
        frame,
        landmarks,
        LEFT_EYE,
        margin_x=0.65,
        margin_y=1.0,
        min_vertical_padding_ratio=0.35
    )

    # Right eye - larger crop
    right_eye = extract_region(
        frame,
        landmarks,
        RIGHT_EYE,
        margin_x=0.65,
        margin_y=1.0,
        min_vertical_padding_ratio=0.35
    )

    # Mouth - include surrounding lip area
    mouth = extract_region(
        frame,
        landmarks,
        MOUTH,
        margin_x=0.45,
        margin_y=1.0,
        min_vertical_padding_ratio=0.40
    )

    return {
        "left_eye": left_eye,
        "right_eye": right_eye,
        "mouth": mouth,
        "face": face
    }
