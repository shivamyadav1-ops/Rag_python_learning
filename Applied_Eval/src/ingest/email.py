"""
Email message (.eml, .msg) ingestion module.

Supports:
1. RFC 822/5322 parsing using Python standard library email parser
2. Structured header block extraction (Subject, From, To, Cc, Date, Message-ID)
3. Plain text body extraction with HTML body conversion fallback
4. Attachment discovery and metadata tagging
"""

import logging
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import List, Union

from langchain_core.documents import Document

from src.ingest.utils import clean_html, clean_text

logger = logging.getLogger(__name__)


def load_email(path: Union[str, Path]) -> List[Document]:
    """
    Ingest and parse an email message (.eml or text .msg) following RFC 822/5322.

    Extracts:
    - Headers: Subject, From, To, Cc, Date, Message-ID
    - Body: Plain text (primary) or converted HTML text (fallback)
    - Attachments: Filenames and MIME content types listed in metadata

    Formats the content in an LLM-friendly structured layout:
        Subject: ...
        From: ...
        To: ...
        Date: ...

        [Email Body Content]

    Args:
        path: Filepath to the email file (.eml).

    Returns:
        List containing a Document object with parsed email content and metadata.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Email file not found: {path}")

    # Read email bytes from file
    raw_bytes = path.read_bytes()

    # Parse using Python's standard library email parser with default modern policy
    msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)

    # Extract standard email headers
    subject = msg.get("subject", "No Subject")
    sender = msg.get("from", "Unknown Sender")
    recipient = msg.get("to", "")
    cc = msg.get("cc", "")
    date_str = msg.get("date", "")
    message_id = msg.get("message-id", "")

    # Extract body content (prefers text/plain; falls back to cleaned text/html)
    plain_body = ""
    html_body = ""
    attachments: List[str] = []

    for part in msg.walk():
        content_type = part.get_content_type()
        content_disposition = str(part.get("Content-Disposition", ""))

        # Check for attachments
        if "attachment" in content_disposition:
            filename = part.get_filename()
            if filename:
                attachments.append(f"{filename} ({content_type})")
            continue

        # Extract plain text or HTML body
        try:
            if content_type == "text/plain" and not plain_body:
                content = part.get_content()
                plain_body = content if isinstance(content, str) else str(content or "")
            elif content_type == "text/html" and not html_body:
                content = part.get_content()
                html_body = content if isinstance(content, str) else str(content or "")
        except Exception as part_err:
            logger.debug(f"Could not extract body part in {path.name}: {part_err}")

    # Use plain text if available, otherwise clean HTML
    if plain_body.strip():
        body_text = clean_text(plain_body)
    elif html_body.strip():
        body_text = clean_html(html_body)
    else:
        body_text = "[No text content found in email body]"

    # Format header block for clear context when retrieved by RAG
    header_lines = [
        f"Subject: {subject}",
        f"From: {sender}",
        f"To: {recipient}",
    ]
    if cc:
        header_lines.append(f"Cc: {cc}")
    if date_str:
        header_lines.append(f"Date: {date_str}")
    if attachments:
        header_lines.append(f"Attachments: {', '.join(attachments)}")

    header_block = "\n".join(header_lines)
    page_content = f"{header_block}\n\n{body_text}".strip()

    metadata = {
        "source": path.name,
        "file_path": str(path.resolve()),
        "doc_type": "email",
        "content_type": "text",
        "subject": str(subject),
        "from": str(sender),
        "to": str(recipient),
        "date": str(date_str),
        "message_id": str(message_id),
        "attachments": attachments,
    }

    return [Document(page_content=page_content, metadata=metadata)]
