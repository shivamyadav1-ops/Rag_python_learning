# Python Foundations for AI Engineering

This repository contains clean, idiomatic Python patterns, common failure modes, practical search/indexing implementations, and hands-on debugging exercises built specifically for AI and Machine Learning engineering.

---

## 📁 Repository Overview

```text
src/ai_engineer/Python/
├── Clean_idiomati_Python.py           # Core idiomatic Python syntax, data structures, generators, & caching
├── 2.Mutability_Scope_&_Failure_Modes.py  # Mutability, scope (LEGB, global, nonlocal), exceptions, & context managers
├── Mini_document_indexer.py           # Inverted index search engine, frequency analysis, & streaming batches
└── exercise.py                        # Common Python failure mode exercises & idiomatic bug fixes
```

---

## 📘 1. Clean & Idiomatic Python (`Clean_idiomati_Python.py`)

### 1.1 Keyword-Only Arguments (`*`)
* **Purpose**: Prevents ambiguous boolean flags and positional errors by forcing arguments defined after `*` to be passed as `key=value`.
```python
def greet(name: str, greeting: str = "Hello", *, shout: bool = False) -> str:
    msg = f"{greeting}, {name}!"
    return msg.upper() if shout else msg

greet("Shivam", shout=True)  # ✅ Explicit and safe
```

### 1.2 Variable Arguments (`*args`, `**kwargs`) & Call-Site Unpacking
* `*args`: Collects extra positional arguments into a `tuple`.
* `**kwargs`: Collects extra named arguments into a `dict`.
* At call-sites: `*` unpacks an iterable into positional arguments; `**` unpacks a dictionary into keyword arguments.
```python
def log(event: str, *tags: str, **meta: object) -> None:
    ...

extra_tags = ["prod", "us-east"]
extra_meta = {"status_code": 200, "user_id": 42}
log("db_query", *extra_tags, **extra_meta)
```

### 1.3 OOP Patterns: Encapsulation, `@property`, and `__repr__`
* `_total`: Private/protected attribute convention.
* `@property`: Read-only property access (`tc.total`) preventing accidental external reassignment.
* `__repr__`: Unambiguous developer representation using `!r`.
```python
class TokenCounter:
    def __init__(self, model: str) -> None:
        self.model = model
        self._total = 0

    def add(self, text: str) -> None:
        self._total += len(text.split())

    @property
    def total(self) -> int:
        return self._total

    def __repr__(self) -> str:
        return f"TokenCounter(model={self.model!r},total={self._total})"
```

### 1.4 Core Data Structures
* **Lists**: Slicing `[1:3]`, extending `.extend()`, popping `.pop()`, and reversing `[::-1]`.
* **Tuples**: Unpacking `x, y = (3, 4)` and extended unpacking `first, *rest = [1, 2, 3, 4]`.
* **Sets**: $O(1)$ fast membership checks (`in`), intersection (`&`), union (`|`), and difference (`-`).
* **Dictionaries**: `.get(key, default)`, `.setdefault(key, [])`, and modern dictionary merging `d1 | d2` (Python 3.9+).
* **`collections.defaultdict`**: Automatically initializes missing keys using a factory function (e.g., `defaultdict(list)`), eliminating `KeyError`.
* **`collections.Counter`**: Frequency table with `.most_common(n)` for finding top-$n$ elements.

### 1.5 Comprehensions
* **List, Dict, & Set**: Transform, filter, and deduplicate in a concise expression.
* **Nested Flattening**: `flat = [x for row in [[1, 2], [3, 4]] for x in row]  # [1, 2, 3, 4]`.

### 1.6 Iterators & Lazy Generators (`yield`)
* **Iterators**: Protocol implementing `__iter__` and `__next__`.
* **Generators (`yield`)**: Lazily stream slices on-demand without buffering the entire dataset in RAM.
* **Generator Expression**: `sum(n**2 for n in range(1_000_000))` computes the sum in $O(1)$ auxiliary space.

### 1.7 Standard-Library Tools (`lru_cache`, `sorted`, `zip`, `enumerate`, `any`/`all`)
* **`@lru_cache(maxsize=...)`**: In-memory memoization cache.
  ```python
  @lru_cache(maxsize=2)
  def slow_square(n: int) -> int:
      time.sleep(1)
      return n * n

  slow_square(5)              # Cache Miss (computes in 1s)
  slow_square(5)              # Cache Hit (instant from RAM)
  slow_square.cache_info()    # CacheInfo(hits=1, misses=1, maxsize=2, currsize=1)
  ```
* **`sorted(..., key=lambda n: -n)`**: Custom sort key.
* **`zip()`**: Combines multiple iterables element-wise into tuples.
* **`enumerate(..., start=1)`**: Generates `(index, value)` pairs with customizable start index.
* **`any()` and `all()`**: Fast short-circuiting boolean checks.

---

## 📙 2. Mutability, Scope, Exceptions & Context Managers (`2.Mutability_Scope_&_Failure_Modes.py`)

### 2.1 Object References & Mutability
* In Python, variables are names pointing to objects in memory.
* `b = a` does **not** create a copy; modifying `b` modifies `a`.
* Appending an object into itself (`b.append(a)`) creates a recursive reference: `[1, 2, 3, [...]]`.

### 2.2 Shallow Copy vs. Deep Copy
* **Shallow Copy** (`a.copy()`, `a[:]`, `list(a)`): Creates a new outer container, but nested mutable objects (e.g., inner lists) are still shared references.
* **Deep Copy** (`copy.deepcopy(a)`): Recursively clones the entire object hierarchy so inner objects are also fully independent copies.

### 2.3 Immutability of Primitives
* Strings, integers, and tuples cannot be altered in-place.
* `x = "hello"; y = x; y += "world"` allocates a new string object `"helloworld"` for `y`; `x` remains `"hello"`.

### 2.4 The Mutable Default Argument Bug (Critical Gotcha)
* **The Bug**: Default arguments are evaluated **once** when the function is defined, **not** each time it is called. Using `def add_tag(tag, tags=[])` causes every call to share and mutate the same list in memory!
* **The Idiomatic Fix**:
  ```python
  # ✅ Always use None as the default for mutable arguments
  def add_tag(tag: str, tags: list | None = None) -> list:
      if tags is None:
          tags = []  # Creates a fresh list per call
      tags.append(tag)
      return tags
  ```

### 2.5 Variable Scope: The LEGB Rule & Modifiers (`global`, `nonlocal`)
Python searches for variable names in this exact order:
1. **L**ocal: Inside the current function.
2. **E**nclosing: In outer enclosing functions (closures/nested functions).
3. **G**lobal: Module-level variables defined at the top of the file.
4. **B**uilt-in: Python's built-in namespace (`len`, `range`, `print`).

* **`global`**: Rebinds a module-level variable from inside a function:
  ```python
  count = 0
  def increment():
      global count
      count += 1
  ```
* **`nonlocal` & Closures**: Modifies a variable in the outer enclosing function without declaring it global:
  ```python
  def make_counter():
      n = 0
      def tick():
          nonlocal n
          n += 1
          return n
      return tick
  ```

### 2.6 Exception Handling & Custom Exceptions
* **`try / except / else / finally`**:
  * `try`: Code that might raise an error.
  * `except`: Gracefully catches specific errors (e.g. `ValueError`, `KeyError`).
  * `else`: Executes only if no exception occurred.
  * `finally`: Guarantees execution for resource cleanup.
* **Custom Exceptions**: Inherit from `Exception` for application-specific error classification:
  ```python
  class APIError(Exception):
      def __init__(self, status: int, message: str) -> None:
          self.status = status
          super().__init__(f"[{status}] {message}")
  ```

### 2.7 Context Managers (`with` & `@contextmanager`)
* Guarantees safe allocation and cleanup of resources (e.g., auto-closing files on success or failure).
* **Custom Context Manager with `@contextmanager`**:
  ```python
  @contextmanager
  def timer(label: str):
      start = time.perf_counter()
      try:
          yield
      finally:
          elapsed = time.perf_counter() - start
          print(f"[{label}] Elapsed: {elapsed:.4f}s")
  ```

---

## 📕 3. Mini Document Indexer (`Mini_document_indexer.py`)

A miniature lexical search engine illustrating document retrieval and tokenization.

### 3.1 Tokenization
* Normalizes input text to lowercase and splits on whitespace:
  ```python
  def tokenize(text: str) -> list[str]:
      return text.lower().split(" ")
  ```

### 3.2 Inverted Index (`defaultdict(set)`)
* Maps each word $\rightarrow$ set of Document IDs containing that word for instant $O(1)$ query lookups:
  ```python
  def build_index(docs: list[str]) -> dict[str, set[int]]:
      index = defaultdict(set)
      for i, doc in enumerate(docs):
          for word in tokenize(doc):
              index[word].add(i)
      return index
  ```

### 3.3 Frequency Analysis (`Counter.most_common`)
* Flattens the corpus and extracts top-$n$ highest frequency words:
  ```python
  def top_words(docs: list[str], n: int = 3) -> list[tuple[str, int]]:
      all_words = [word for doc in docs for word in tokenize(doc)]
      return Counter(all_words).most_common(n)
  ```

### 3.4 Generator Batching (`yield`)
* Streams document batches lazily, ensuring memory-efficient processing for LLMs and embedding models:
  ```python
  def stream_batches(docs: list[str], size: int) -> Iterator[list[str]]:
      for i in range(0, len(docs), size):
          yield docs[i:i + size]
  ```

---

## 🛠️ 4. Failure Mode Exercises (`exercise.py`)

Hands-on exercises debugging and fixing common Python failure modes:

1. **`add_to_total(n)`**: Fixed `UnboundLocalError` by declaring `global total`.
2. **`make_adder(values=None)`**: Fixed shared mutable default list by using `values | None = None` and initializing inside the function.
3. **`read_file(path)`**: Fixed potential file descriptor leaks using `with open(path) as f:`.
4. **`parse_ids(raw)`**: Handled conversion errors safely using `try...except ValueError` to prevent unexpected crashes on dirty input data.
5. **`double_evens(nums)`**: Cleaned redundant branching into an idiomatic list comprehension `[n * 2 for n in nums if n % 2 == 0]`.

---

## 🚀 How to Run the Programs

Run any of the modules using Python 3:

```bash
# 1. Clean and Idiomatic Python
python3 src/ai_engineer/Python/Clean_idiomati_Python.py

# 2. Mutability, Scope, Exceptions, and Context Managers
python3 src/ai_engineer/Python/2.Mutability_Scope_\&_Failure_Modes.py

# 3. Mini Document Indexer
python3 src/ai_engineer/Python/Mini_document_indexer.py

# 4. Bug Fix Exercises
python3 src/ai_engineer/Python/exercise.py
```
# Rag_python_learning
