
from typing import Callable, TypeVar

# ==============================================================================
# 1. Type Hints & Union Types
# ==============================================================================
# In Python 3.10+, the pipe operator `|` is the standard syntax for Union types:
# `str | int | float` is equivalent to `Union[str, int, float]`.
def parse(val: str | int | float) -> str:
    print(type(val))
    return str(val)

print(parse("hi"))
print(parse(1))
print(parse(1.0))


# ==============================================================================
# 2. Callable (Typing Functions as Arguments)
# ==============================================================================
# `Callable[[ArgType1, ArgType2], ReturnType]` defines the signature of a callback.
# Here, `fn` must be a function taking (str, int) and returning bool.
def log(text: str, n: int) -> bool:
    print(text, n)
    return True

def run(fn: Callable[[str, int], bool], text: str, n: int) -> bool:
    return fn(text, n)

run(log, "hi", 1)


# ==============================================================================
# 3. Generics with TypeVar
# ==============================================================================
# TypeVar allows you to write functions that work over generic types while
# preserving type information between arguments and return types.
T = TypeVar("T")

def first(items: list[T]) -> T:
    """Returns the first element of a list, retaining the element's specific type."""
    return items[0]

first([1, 2, 3])      # Static type checker infers return type as `int`
first(["a", "b"])     # Static type checker infers return type as `str`


# ==============================================================================
# 4. Standard Library Dataclasses
# ==============================================================================
# `@dataclass` auto-generates __init__, __repr__, and __eq__ methods.
# For mutable default values (like lists or dicts), ALWAYS use `default_factory`
# to prevent all instances from sharing the same mutable object in memory.
from dataclasses import dataclass, field

@dataclass 
class Document:
    id: int
    content: str
    tags: list[str] = field(default_factory=list)
    score: float = 0.0

    def word_count(self) -> int:
        return len(self.content.split())

doc = Document(id=1, content="hi i am new ")
print(doc)

# `frozen=True` makes instances immutable (read-only); modifying attributes raises FrozenInstanceError.
@dataclass(frozen=True)
class Point:
    x: float
    y: float
    
p = Point(1.0, 2.0)
print(p.x)


# ==============================================================================
# 5. Pydantic v2: Data Validation & Settings Management
# ==============================================================================
# Pydantic parses and validates data at runtime (unlike standard dataclasses).
# Constraints: `gt=0` (greater than 0), `le=8192` (less than or equal to 8192).
from pydantic import BaseModel, Field, field_validator

class EmbeddingRequest(BaseModel):
    text: str
    model: str = "openai/text-embedding-3-small"
    max_tokens: int = Field(default=512, gt=0, le=8192)

    # In Pydantic v2, field validators must be decorated with @classmethod
    # and pass the field name as a string to @field_validator.
    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text cannot be empty")
        return v.strip()


req = EmbeddingRequest(text="Hello", max_tokens=256)
print(req.text)
print(req.model)

# --- Pydantic Serialization / Deserialization ---
# 1. Export to Python dictionary:
print(req.model_dump())        # → {'text': 'Hello', 'model': '...', 'max_tokens': 256}

# 2. Export to JSON string:
print(req.model_dump_json())   # → '{"text":"Hello",...}'

# 3. Parse and validate from external dict (e.g. JSON from an API payload):
data = {"text": "hello", "max_tokens": 128}
print(EmbeddingRequest.model_validate(data))


# ==============================================================================
# 6. Static vs Runtime Type Checking
# ==============================================================================
def double(n: int) -> int:
    return n * 2

# Python does NOT enforce type hints at runtime: double("hello") runs and outputs "hellohello".
# However, static type checkers (Pyright, Mypy) will flag this as a type violation:
double("hello")  # type: ignore # Expected error: Argument of type "str" is not assignable to "int"


# Project

# In Pydantic v2, use `Field(default_factory=...)` for mutable defaults (lists/dicts).
# Do not mix `dataclasses.field` inside Pydantic models.
from pydantic import BaseModel, Field, ValidationError, field_validator


# TODO 1: Create Chunk model representing text chunks with embeddings and metadata
class Chunk(BaseModel):
    id: int
    text: str
    # Use Field(default_factory=list) so each instance gets a fresh list
    embedding: list[float] = Field(default_factory=list)
    # Fixed typo ('metadta' -> 'metadata') and using Pydantic Field
    metadata: dict[str, str] = Field(default_factory=dict)


# TODO 2: Create a Pydantic model `SearchRequest` with:
#   - query: str  (must not be empty after stripping)
#   - top_k: int  (default 5, must be between 1 and 20)
#   - model: str  (default "text-embedding-3-small")
# NOTE: Must be defined at top-level (not indented inside Chunk).
class SearchRequest(BaseModel):
    query: str
    # Field constraints: ge = greater than or equal to, le = less than or equal to
    top_k: int = Field(default=5, ge=1, le=20)
    model: str = Field(default="text-embedding-3-small")

    # In Pydantic v2, @field_validator MUST specify the field name as a string:
    @field_validator("query")
    @classmethod
    def check_empty_query(cls, v: str) -> str:
        # Strip whitespace and ensure the query is not empty
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Query cannot be empty or whitespace only")
        return cleaned


# TODO 3: Write a typed function
#   build_chunks(texts: list[str]) -> list[Chunk]
#   that takes a list of strings and returns Chunk objects with sequential ids
def build_chunks(texts: list[str]) -> list[Chunk]:
    """Converts a list of texts into Chunk models with sequential 0-indexed IDs."""
    # List comprehension is idiomatic and clean
    return [Chunk(id=i, text=t) for i, t in enumerate(texts)]


# TODO 4: Write a typed function
#   filter_chunks(chunks: list[Chunk], min_words: int = 5) -> list[Chunk]
#   that returns only chunks whose text has at least min_words words
def filter_chunks(chunks: list[Chunk], min_words: int = 5) -> list[Chunk]:
    """Returns only chunks whose text contains at least `min_words` words."""
    # split() without arguments splits on any whitespace sequence
    return [chunk for chunk in chunks if len(chunk.text.split()) >= min_words]


if __name__ == "__main__":
    print("\n--- Project Demo ---")

    # 1. Build chunks with sequential IDs
    chunks = build_chunks(["hello world", "Python is great for AI engineering", "hi"])
    print("Built chunks:")
    for c in chunks:
        print(" ", c)

    # 2. Filter chunks:
    # "hello world" -> 2 words (filtered out when min_words=3)
    # "Python is great for AI engineering" -> 6 words (kept)
    # "hi" -> 1 word (filtered out)
    filtered = filter_chunks(chunks, min_words=3)
    print("\nFiltered chunks (min_words=3):")
    for c in filtered:
        print(" ", c)

    # 3. Valid search request (validates whitespace stripping & default/custom top_k)
    req = SearchRequest(query="  vector search  ", top_k=3)
    print("\nSearchRequest:")
    print(f"  query: '{req.query}' (whitespace successfully stripped)")
    print(f"  top_k: {req.top_k}")
    print(f"  model: {req.model}")

    # 4. Validation error test:
    # top_k=99 violates the `le=20` constraint.
    # We wrap it in try/except so the script demonstrates validation without crashing.
    print("\nTesting validation constraint (top_k=99 exceeds max 20):")
    try:
        bad = SearchRequest(query="test", top_k=99)
    except ValidationError as e:
        print("  Successfully caught expected ValidationError:")
        for err in e.errors():
            print(f"   -> Field '{err['loc'][0]}': {err['msg']}")