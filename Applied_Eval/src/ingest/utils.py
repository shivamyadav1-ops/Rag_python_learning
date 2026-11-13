"""
Text and document cleaning utilities for multi-format ingestion.
"""

import html
import re

# Pattern to detect video/audio timestamps (e.g. "00:00", "[01:23]", "(12:34:56)")
TIMESTAMP_PATTERN = re.compile(r"[\[\(]?\b\d{1,2}:\d{2}(?::\d{2})?\b[\]\)]?")


def clean_transcript(text: str) -> str:
    """
    Clean video or audio transcript text by removing timestamps and normalizing whitespace.

    Maintains full backward compatibility with the existing transcript ingestion pipeline.
    """
    if not text:
        return ""
    # Remove timestamps such as [00:15] or (12:30)
    text = TIMESTAMP_PATTERN.sub(" ", text)
    # Collapse multiple consecutive whitespace characters into a single space
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_text(text: str) -> str:
    """
    Standardize raw extracted text from documents, PDFs, and OCR.

    - Removes NULL bytes and control characters
    - Normalizes non-breaking spaces and irregular unicode whitespaces
    - Collapses excessive blank lines while preserving paragraph boundaries
    """
    if not text:
        return ""

    # Remove null bytes and control characters (except newline, tab, carriage return)
    text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)

    # Normalize unicode spaces to standard ASCII space
    text = text.replace("\u00a0", " ").replace("\u200b", "")

    # Replace multiple spaces with a single space (excluding newlines)
    text = re.sub(r"[ \t]+", " ", text)

    # Collapse more than two consecutive newlines into double newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_html(html_str: str) -> str:
    """
    Strip HTML tags and convert formatting into clean, readable plain text.

    Useful for HTML email bodies and rich-text exports.
    """
    if not html_str:
        return ""

    # Remove script, style, and head blocks
    cleaned = re.sub(r"<(script|style|head)[^>]*>.*?</\1>", "", html_str, flags=re.DOTALL | re.IGNORECASE)

    # Convert structural HTML line breaks and paragraphs into newlines
    cleaned = re.sub(r"<br\s*/?>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</p>", "\n\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</div>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</li>", "\n", cleaned, flags=re.IGNORECASE)

    # Strip remaining HTML tags
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)

    # Unescape HTML entities (e.g. &amp;, &lt;, &gt;, &quot;)
    cleaned = html.unescape(cleaned)

    # Normalize spaces
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()
