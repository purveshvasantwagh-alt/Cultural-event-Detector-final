# utils/image_utils.py

import os

from PIL import Image


VALID_IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
]


def is_valid_image_file(file_path: str) -> bool:
    """
    Check if file extension is supported.
    """

    extension = os.path.splitext(file_path)[1].lower()

    return extension in VALID_IMAGE_EXTENSIONS


def load_image(image_path: str) -> Image.Image:
    """
    Safely load image and convert to RGB.
    """

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if not is_valid_image_file(image_path):
        raise ValueError(
            f"Unsupported image format: {image_path}"
        )

    try:

        image = Image.open(image_path)

        image = image.convert("RGB")

        return image

    except Exception as e:

        raise RuntimeError(
            f"Failed to load image: {str(e)}"
        )


def resize_image(
    image: Image.Image,
    max_size: int = 512
) -> Image.Image:
    """
    Resize image while preserving aspect ratio.

    Useful for:
    - faster inference
    - lower GPU memory
    - Colab optimization
    """

    width, height = image.size

    if max(width, height) <= max_size:
        return image

    scale = max_size / max(width, height)

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized_image = image.resize(
        (new_width, new_height)
    )

    return resized_image


def prepare_image(
    image_path: str,
    max_size: int = 512
) -> Image.Image:
    """
    Full image preprocessing pipeline.
    """

    image = load_image(image_path)

    image = resize_image(
        image,
        max_size=max_size
    )

    return image


def get_image_info(image: Image.Image) -> dict:
    """
    Return image metadata.
    """

    width, height = image.size

    return {
        "width": width,
        "height": height,
        "mode": image.mode
    }


# =========================================================
# TESTING
# =========================================================

if __name__ == "__main__":

    sample_path = "sample.jpg"

    if os.path.exists(sample_path):

        image = prepare_image(sample_path)

        info = get_image_info(image)

        print("\nIMAGE INFO:\n")

        print(info)

    else:

        print(
            "Place a test image named "
            "'sample.jpg' in this directory."
        )