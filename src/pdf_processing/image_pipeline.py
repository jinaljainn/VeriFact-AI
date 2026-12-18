
from src.pdf_processing.image_extractor import extract_image_text
from src.semantic_extraction.semantic_extraction import extract_semantic_pieces
from src.embeddings.embedding_generator import generate_embeddings_from_pieces


def process_uploaded_image(image_bytes):
    """
    Process an uploaded image for fact verification.

    1. Extract text using OCR.
    2. Convert text into semantic pieces.
    3. Generate embeddings.

    Returns data in the same structure as the PDF pipeline.
    """

    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    print("\nStep 1: Extracting text from image...")

    extracted_text = extract_image_text(image_bytes)

    if not extracted_text.strip():
        raise ValueError(
            "No readable text was found in the uploaded image."
        )

    print("Image text extracted successfully.")

    pages = [
        {
            "page_number": 1,
            "text": extracted_text
        }
    ]

    print("\nStep 2: Extracting semantic pieces...")

    semantic_pieces = extract_semantic_pieces(pages)

    if not semantic_pieces:
        raise ValueError(
            "No semantic pieces could be extracted from the image."
        )

    print("Total semantic pieces:", len(semantic_pieces))

    print("\nStep 3: Generating embeddings...")

    embeddings = generate_embeddings_from_pieces(
        semantic_pieces
    )

    if not embeddings:
        raise ValueError("Image embedding generation failed.")

    print("Total embeddings:", len(embeddings))

    print("\nImage processing completed successfully!")

    return {
        "pages": pages,
        "extracted_text": extracted_text,
        "semantic_pieces": semantic_pieces,
        "embeddings": embeddings,
        "total_pages": 1,
        "total_pieces": len(semantic_pieces)
    }
