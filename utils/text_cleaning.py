# utils/text_cleaning.py

import re
import html


def remove_urls(text: str) -> str:
    """
    Remove URLs from text.
    """

    url_pattern = r"http\S+|www\S+|https\S+"

    return re.sub(url_pattern, "", text)


def remove_html_tags(text: str) -> str:
    """
    Remove HTML tags.
    """

    clean = re.compile(r"<.*?>")

    return re.sub(clean, "", text)


def remove_extra_whitespace(text: str) -> str:
    """
    Normalize whitespace.
    """

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def remove_special_characters(text: str) -> str:
    """
    Remove unnecessary special characters
    while preserving cultural names and punctuation.
    """

    text = re.sub(r"[^a-zA-Z0-9\s.,!?;:'\"()-]", "", text)

    return text


def decode_html_entities(text: str) -> str:
    """
    Convert HTML entities into readable text.
    """

    return html.unescape(text)


def clean_text(text: str) -> str:
    """
    Full text cleaning pipeline.
    """

    text = decode_html_entities(text)

    text = remove_html_tags(text)

    text = remove_urls(text)

    text = remove_special_characters(text)

    text = remove_extra_whitespace(text)

    return text


def chunk_text(
    text: str,
    chunk_size: int = 300,
    overlap: int = 50
):
    """
    Split text into overlapping chunks.

    Parameters:
    ----------
    text : str
        Input text

    chunk_size : int
        Number of words per chunk

    overlap : int
        Number of overlapping words

    Returns:
    -------
    chunks : list
        List of text chunks
    """

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = words[start:end]

        chunks.append(" ".join(chunk))

        start += chunk_size - overlap

    return chunks


# =========================================================
# TESTING
# =========================================================

if __name__ == "__main__":

    sample_text = """
    <html>
    Holi is a Hindu festival of colors.
    Visit: https://example.com
    Celebrated widely in India!
    </html>
    """

    cleaned = clean_text(sample_text)

    print("\nCLEANED TEXT:\n")
    print(cleaned)

    print("\nTEXT CHUNKS:\n")

    chunks = chunk_text(cleaned)

    for idx, chunk in enumerate(chunks):
        print(f"Chunk {idx+1}:")
        print(chunk)
        print()