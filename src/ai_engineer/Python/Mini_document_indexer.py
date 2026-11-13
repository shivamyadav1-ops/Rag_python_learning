from collections import Counter, defaultdict
from typing import Iterator

# ==============================================================================
# SAMPLE CORPUS (Mini dataset of documents)
# ==============================================================================
DOCS = [
    "Python is great for AI engineering",  # Doc 0
    "AI engineering needs clean Python",   # Doc 1
    "Generators make streaming easy",       # Doc 2
    "Clean code beats clever code"          # Doc 3
]


# ==============================================================================
# 1. TOKENIZATION
# ==============================================================================
def tokenize(text: str) -> list[str]:
    """Normalizes text to lowercase and splits it into individual words."""
    return text.lower().split(" ")  # Normalizes case to ensure case-insensitive matching


# ==============================================================================
# 2. INVERTED INDEX BUILDER
# ==============================================================================
# An Inverted Index maps each word -> set of document IDs where it appears.
# This is the foundational data structure behind search engines & BM25 retrieval.
def build_index(docs: list[str]) -> dict[str, set[int]]:
    """Builds an inverted index mapping each word to a set of document IDs."""
    index = defaultdict(set)        # Auto-creates an empty set() for any unseen word
    for i, doc in enumerate(docs):   # 'i' serves as the Document ID (0, 1, 2, ...)
        for word in tokenize(doc):  # Extract each token from document
            index[word].add(i)      # Add doc ID to set (sets automatically prevent duplicates)
    return index                    # Returns inverted index lookup table


# ==============================================================================
# 3. FREQUENCY ANALYSIS (TOP WORDS)
# ==============================================================================
def top_words(docs: list[str], n: int = 3) -> list[tuple[str, int]]:
    """Finds the 'n' most frequent words across all documents using Counter."""
    # Nested comprehension: flattens words across all documents into a single list
    all_words = [word for doc in docs for word in tokenize(doc)]
    # Counter tallies frequencies, and .most_common(n) extracts top-n tuples: [('word', count)]
    return Counter(all_words).most_common(n)


# ==============================================================================
# 4. STREAMING BATCHES (GENERATOR)
# ==============================================================================
# Yields batches on-the-fly to prevent loading entire datasets into memory.
# Essential for batching inputs to LLMs and embedding models.
def stream_batches(docs: list[str], size: int) -> Iterator[list[str]]:
    """Streams slices of documents of given batch size using lazy evaluation."""
    for i in range(0, len(docs), size):
        yield docs[i:i + size]      # Pauses execution and yields the slice to caller


# ==============================================================================
# DEMO & EXECUTION
# ==============================================================================
if __name__ == "__main__":
    print("--- 1. INVERTED INDEX ---")
    index = build_index(DOCS)
    print("Index mapping:", dict(index))
    
    # Query example: Find documents containing "python"
    query = "python"
    matching_doc_ids = index.get(query, set())
    print(f"\nDocuments containing '{query}': {matching_doc_ids}")
    for doc_id in matching_doc_ids:
        print(f"  [Doc {doc_id}]: {DOCS[doc_id]}")

    print("\n--- 2. TOP 3 MOST FREQUENT WORDS ---")
    print(top_words(DOCS, n=3))

    print("\n--- 3. STREAMING IN BATCHES OF 2 ---")
    for batch_num, batch in enumerate(stream_batches(DOCS, size=2), start=1):
        print(f"Batch {batch_num}: {batch}")