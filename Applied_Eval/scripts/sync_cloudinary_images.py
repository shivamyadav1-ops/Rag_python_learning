#!/usr/bin/env python3
"""
Sync local flowchart and diagram images with Cloudinary CDN.

This script:
1. Verifies Cloudinary credentials from .env.
2. Identifies all image assets in data/uploads/ and existing image chunks in data/chunks.json.
3. Uploads images to Cloudinary (using on-disk SHA256 cache so duplicates are never re-uploaded).
4. Attaches the Cloudinary CDN link and Markdown preview to chunk contents.
5. Updates chunk metadata with `image_url` and `cloudinary_url`.
6. Updates data/chunks.json and re-indexes ChromaDB.
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv()

from src.ingest import (
    load_chunks_from_json,
    save_chunks_to_json,
    is_cloudinary_configured,
    get_cloudinary_status,
    upload_image_to_cloudinary,
)
from src.retriever import build_vectorstore


def sync_images_to_cloudinary() -> None:
    status = get_cloudinary_status()
    print("==================================================")
    print("   Cloudinary RAG Image Synchronization")
    print("==================================================")
    print(f"Status: {'CONNECTED' if status['configured'] else 'NOT CONFIGURED'}")
    print(f"Cloud Name: {status['cloud_name']}")
    print("--------------------------------------------------")

    if not status["configured"]:
        print("\nERROR: Cloudinary credentials not configured.")
        print("Please add to .env:")
        print("  CLOUDINARY_URL=cloudinary://<api_key>:<api_secret>@<cloud_name>")
        print("OR:")
        print("  CLOUDINARY_CLOUD_NAME=<your_cloud_name>")
        print("  CLOUDINARY_API_KEY=<your_api_key>")
        print("  CLOUDINARY_API_SECRET=<your_api_secret>\n")
        return

    # 1. First upload any raw images in data/uploads/
    upload_dir = Path("data/uploads")
    image_extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
    uploaded_urls = {}

    if upload_dir.is_dir():
        for img_file in upload_dir.iterdir():
            if img_file.is_file() and img_file.suffix.lower() in image_extensions:
                print(f"Uploading '{img_file.name}' to Cloudinary...")
                url = upload_image_to_cloudinary(img_file, folder="rag_figures")
                if url:
                    uploaded_urls[img_file.name] = url
                    print(f"  -> CDN URL: {url}")
                else:
                    print(f"  -> Upload failed or skipped.")

    # 2. Update data/chunks.json
    chunks_path = Path("data/chunks.json")
    if not chunks_path.is_file():
        print("No data/chunks.json found to update.")
        return

    chunks = load_chunks_from_json(chunks_path)
    updated_count = 0

    for chunk in chunks:
        source_name = chunk.metadata.get("source", "")
        file_path = chunk.metadata.get("file_path", "")
        ctype = chunk.metadata.get("content_type", "")
        dtype = chunk.metadata.get("doc_type", "")

        # Check if chunk is an image/flowchart
        is_image_chunk = (
            dtype == "image"
            or "flowchart" in ctype
            or Path(source_name).suffix.lower() in image_extensions
        )

        if not is_image_chunk:
            continue

        cld_url = chunk.metadata.get("image_url") or chunk.metadata.get("cloudinary_url")

        # If not already attached, look up from uploaded_urls or upload file
        if not cld_url:
            if source_name in uploaded_urls:
                cld_url = uploaded_urls[source_name]
            elif file_path and Path(file_path).is_file():
                cld_url = upload_image_to_cloudinary(file_path, folder="rag_figures")
            elif (upload_dir / source_name).is_file():
                cld_url = upload_image_to_cloudinary(upload_dir / source_name, folder="rag_figures")

        if cld_url:
            chunk.metadata["image_url"] = cld_url
            chunk.metadata["cloudinary_url"] = cld_url

            # Ensure markdown image link is in page_content
            if cld_url not in chunk.page_content:
                header = (
                    f"![Visual Figure / Flowchart: {source_name}]({cld_url})\n\n"
                    f"**Image CDN Link**: {cld_url}\n\n"
                )
                chunk.page_content = header + chunk.page_content

            updated_count += 1

    if updated_count > 0:
        save_chunks_to_json(chunks, chunks_path)
        print(f"\nUpdated {updated_count} image chunk(s) in {chunks_path} with Cloudinary URLs!")

        # Update ChromaDB vectorstore
        print("Re-indexing updated image chunks into ChromaDB...")
        vs = build_vectorstore()
        image_chunks = [c for c in chunks if c.metadata.get("image_url")]
        if image_chunks:
            vs.add_documents(image_chunks)
            print(f"Successfully re-indexed {len(image_chunks)} chunks with Cloudinary URLs into ChromaDB!")
    else:
        print("No unlinked image chunks needed updating.")


if __name__ == "__main__":
    sync_images_to_cloudinary()
