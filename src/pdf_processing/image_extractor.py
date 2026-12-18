
import os
import shutil
from io import BytesIO

import pytesseract
from PIL import Image


# --------------------------------------------------
# CONFIGURE TESSERACT FOR WINDOWS AND STREAMLIT CLOUD
# --------------------------------------------------

if os.name == "nt":

    windows_tesseract = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

    if os.path.exists(windows_tesseract):
        pytesseract.pytesseract.tesseract_cmd = windows_tesseract

else:

    tesseract_path = shutil.which("tesseract")

    if tesseract_path:
        pytesseract.pytesseract.tesseract_cmd = tesseract_path


# --------------------------------------------------
# IMAGE TEXT EXTRACTION
# --------------------------------------------------

def extract_image_text(image_bytes):
    """
    Extract readable English text from an uploaded image
    using Tesseract OCR.

    Supports JPG, JPEG and PNG images.
    """

    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    try:

        image = Image.open(BytesIO(image_bytes))

        # Convert image to RGB for OCR compatibility
        image = image.convert("RGB")

        # Extract English text
        extracted_text = pytesseract.image_to_string(
            image,
            lang="eng"
        )

        extracted_text = extracted_text.strip()

        if not extracted_text:
            raise ValueError(
                "No readable text was detected in this image."
            )

        return extracted_text

    except Exception as error:

        raise RuntimeError(
            f"Image text extraction failed: {error}"
        ) from error
