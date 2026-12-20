import cv2
import numpy as np

IMAGE_SIZE = 224

def preprocess_webcam_crop(image):
    """
    Preprocess a webcam crop for MobileNetV2 prediction.
    Input: BGR image from OpenCV.
    Output: Normalized batch of shape (1, 224, 224, 3).
    """

    if image is None or image.size == 0:
        raise ValueError("Invalid image crop.")

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Preserve aspect ratio
    height, width = image.shape[:2]
    scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Add black padding
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

    x_offset = (IMAGE_SIZE - new_width) // 2
    y_offset = (IMAGE_SIZE - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    # Normalize to [0, 1]
    image_array = canvas.astype(np.float32) / 255.0

    # MobileNetV2 expects [-1, 1]
    image_array = (image_array * 2.0) - 1.0

    # Add batch dimension
    return np.expand_dims(image_array, axis=0)