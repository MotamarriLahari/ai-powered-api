import io

import numpy as np
from PIL import Image

TARGET_SIZE = (224, 224)


def load_image(image_file):
    """
    Load an uploaded image file into a PIL Image.

    Args:
        image_file: File-like object from Flask request.files.

    Returns:
        PIL.Image.Image: RGB image.
    """
    return Image.open(io.BytesIO(image_file.read())).convert("RGB")


def resize_image(image, size=TARGET_SIZE):
    """
    Resize a PIL image to the target dimensions.

    Args:
        image: PIL.Image.Image instance.
        size: Tuple of (width, height). Defaults to 224x224.

    Returns:
        PIL.Image.Image: Resized image.
    """
    return image.resize(size)


def image_to_array(image):
    """
    Convert a PIL image to a normalized numpy array with values in [0, 1].

    Args:
        image: PIL.Image.Image instance.

    Returns:
        numpy.ndarray: Float32 array with shape (height, width, channels).
    """
    array = np.array(image, dtype=np.float32)
    return array / 255.0


def add_batch_dimension(array):
    """
    Add a batch dimension for model input.

    Args:
        array: numpy.ndarray with shape (height, width, channels).

    Returns:
        numpy.ndarray: Array with shape (1, height, width, channels).
    """
    return np.expand_dims(array, axis=0)


def preprocess_image(image_file, target_size=TARGET_SIZE):
    """
    Full preprocessing pipeline for model inference.

    Args:
        image_file: File-like object from Flask request.files.
        target_size: Tuple of (width, height) for resizing.

    Returns:
        numpy.ndarray: Batch-ready array for model.predict().
    """
    image = load_image(image_file)
    image = resize_image(image, size=target_size)
    array = image_to_array(image)
    return add_batch_dimension(array)
