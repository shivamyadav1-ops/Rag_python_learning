# ==============================================================================
# 1. BARE `*` -> Keyword-Only Argument Enforcer
# ==============================================================================
# The bare `*` is not a parameter; it acts as a separator.
# Any parameter defined AFTER `*` MUST be passed explicitly by keyword name.
# This prevents confusing boolean flags or ambiguous positional arguments.
from collections.abc import Generator


def greet(name: str, greeting: str = "Hello", *, shout: bool = False) -> str:
    """Greets a user with an optional greeting and customizable shout flag.
    
    Args:
        name: Name of the person to greet (positional or keyword).
        greeting: Greeting prefix (defaults to 'Hello').
        shout: Keyword-only flag. If True, returns upper-case greeting.
    """
    msg = f"{greeting}, {name}!"
    return msg.upper() if shout else msg


# Valid: 'shout' is passed explicitly by keyword name
print(greet("Shivam"))
print(greet("shivam", shout=True))

# Invalid (raises TypeError): positional argument for 'shout' is not allowed
# greet("shivam", "Hello", True)
# -> TypeError: greet() takes from 1 to 2 positional arguments but 3 were given


# ==============================================================================
# 2. `*tags` -> Variable Positional Arguments (*args)
# 3. `**meta` -> Variable Keyword Arguments (**kwargs)
# ==============================================================================
# `*tags`: Gathers any extra positional arguments into a TUPLE.
#          The type annotation `*tags: str` indicates each element in the tuple is a `str`.
#
# `**meta`: Gathers any extra named arguments (key=value) into a DICT.
#           The type annotation `**meta: object` indicates values can be of any type.
def log(event: str, *tags: str, **meta: object) -> None:
    """Logs an application or model event with arbitrary tags and metadata."""
    print(f"Event: {event}")
    print(f"Tags  (tuple from *tags): {tags}")
    print(f"Meta  (dict from **meta): {meta}")


# Example Call:
# - "api_call"                  -> binds to 'event'
# - "llm", "retry"              -> packed into tuple `tags = ('llm', 'retry')`
# - model="gpt", latency_ms=120 -> packed into dict `meta = {'model': 'gpt', 'latency_ms': 120}`
log("api_call", "llm", "retry", model="gpt", latency_ms=120)


# ==============================================================================
# 4. UNPACKING WITH `*` AND `**` (At Function Call Sites)
# ==============================================================================
# `*` unpacks an iterable (list/tuple) into positional arguments.
# `**` unpacks a dictionary into keyword arguments.
extra_tags = ["prod", "us-east"]
extra_meta = {"status_code": 200, "user_id": 42}

log("database_query", *extra_tags, **extra_meta)


# ==============================================================================
# 5. CLASSES & OOP PATTERNS (Encapsulation, @property, __repr__)
# ==============================================================================
class TokenCounter:
    """Tracks token/word counts across LLM interactions.
    
    Demonstrates:
    - Encapsulation using `_total` (convention for protected/internal attribute).
    - `@property` getter for read-only access (prevents external direct mutation).
    - `__repr__` for clear, debuggable developer representation with `!r` formatting.
    """

    def __init__(self, model: str) -> None:
        self.model = model
        self._total = 0  # Protected member: internal accumulator

    def add(self, text: str) -> None:
        """Splits incoming text and increments the total token counter."""
        self._total += len(text.split())

    @property
    def total(self) -> int:
        """Read-only property providing safe access to internal total."""
        return self._total

    def __repr__(self) -> str:
        """Returns unambiguous representation with quoted model string via '!r'."""
        return f"TokenCounter(model={self.model!r},total={self._total})"


# Usage:
tc = TokenCounter("demo")
tc.add("hi shivam yadav ")
print(tc.total)  # Read via @property getter
print(tc)        # Evaluates __repr__


# ==============================================================================
# 6. CORE DATA STRUCTURES: Lists, Tuples, Sets, Dicts & Collections
# ==============================================================================

# --- Lists: Mutable, ordered sequences ---
docs = ["a", "b", "c"]
docs.append("d")             # Append single item: ['a', 'b', 'c', 'd']
docs.extend(["e", "f"])      # Extend with iterable: ['a', 'b', 'c', 'd', 'e', 'f']
docs.pop()                   # Remove and return last item: removes 'f'
docs[1:3]                    # Slicing [start:stop] -> ['b', 'c'] (stop is non-inclusive)
docs[::-1]                   # Idiomatic reverse copy via slice with step -1

# --- Tuples: Immutable sequences & unpacking ---
point = (3, 4)
x, y = point                 # Basic tuple unpacking
first, *rest = [1, 2, 3, 4]  # Extended unpacking: first=1, rest=[2, 3, 4]

# --- Sets: Unordered collection of unique, hashable items ---
tags = {"ai", "ml", "ai"}     # Duplicate 'ai' is automatically discarded -> {'ai', 'ml'}
"ai" in tags                  # O(1) average-time complexity membership check
{"a", "b"} & {"b", "c"}       # Intersection -> {'b'} (items in both)
{"a", "b"} | {"b", "c"}       # Union -> {'a', 'b', 'c'} (all unique items)
{"a", "b"} - {"b", "c"}       # Difference -> {'a'} (items in first but not second)

# --- Dictionaries: Key-value mapping ---
from typing import Any
user: dict[str, Any] = {"name": "Shivam", "role": "AI Eng"}
user.get("age", 0)                        # Safe key access: returns default 0 instead of raising KeyError
user.setdefault("skills", []).append("python")  # Sets default list if key is missing, then appends
print(user)
user = {**user, "city": "Delhi"}          # Merge into a new dict using dictionary unpacking
user | {"city": "Delhi"}                  # Merge using union operator '|' (Python 3.9+)

# --- collections.defaultdict & Counter ---
from collections import defaultdict, Counter

# defaultdict: Eliminates KeyError by automatically creating values using a factory function
groups = defaultdict(list)
groups["ai"].append("doc1")   # "ai" key is auto-created with [] if absent
print(groups)                 # Output: defaultdict(<class 'list'>, {'ai': ['doc1']})

# Counter: Frequency table for hashable elements
# .most_common(n) returns the top n highest frequency items as (element, count) tuples
Counter("mississippi").most_common(2)     # [('i', 4), ('s', 4)]


# ==============================================================================
# 7. COMPREHENSIONS (List, Dict, Set & Flattening)
# ==============================================================================
nums = [1, 2, 3, 4]

# List Comprehension: Transform elements
square = [n * 2 for n in nums]

# List Comprehension with Filter Condition
evens = [n for n in nums if n % 2 == 0]

# Dict Comprehension: Map items to key-value pairs
lookup = {n: n**2 for n in nums}

# Set Comprehension: Deduplicate and transform (word lengths)
unique = {len(w) for w in ["hi", "yo", "hey"]}  # len("hi")=2, len("yo")=2, len("hey")=3 -> {2, 3}
print(unique)

# Nested Comprehension: Flattening a 2D matrix into a 1D list
# Equivalent to: for row in matrix: for x in row: append(x)
flat = [x for row in [[1, 2], [3, 4]] for x in row]


# ==============================================================================
# 8. ITERATORS & GENERATORS (Streaming & Memory Efficiency)
# ==============================================================================
# Anything implementing `__iter__` is iterable.
# `for` loops call `iter()` to obtain an iterator, then call `next()` until StopIteration.
it = iter([10, 20])
print(next(it))  # Returns 10
next(it)         # Returns 20
# next(it)       # Raises StopIteration exception because sequence is exhausted


# Generator Function: Uses `yield` to produce values lazily on-demand
def read_chunks(items: list[str], size: int) -> Generator[list[str], None, None]:
    """Yields successive slices of size `size` from items."""
    for i in range(0, len(items), size):
        yield items[i:i + size]


for batch in read_chunks(["a", "b", "c", "d", "e"], 2):
    print(batch)

# Generator Expression: Evaluates lazily without allocating a 1,000,000-item list in RAM
# Essential for streaming large files, paginated DB/API responses, and LLM token streams
total = sum(n**2 for n in range(1_000_000))
print(total)


# ==============================================================================
# 9. STANDARD-LIBRARY TOOLS EVERY AI ENGINEER MUST KNOW
# ==============================================================================
from collections import deque, namedtuple
from itertools import chain, islice, groupby, batched
from functools import lru_cache, partial
from pathlib import Path
import json, re, datetime as dt


import time

# --- functools.lru_cache: In-memory memoization cache for pure/expensive functions ---
@lru_cache(maxsize=2)
def slow_square(n: int) -> int:
    """Computes square with Least-Recently-Used (LRU) caching."""
    print(f"  [Computing {n} * {n}...] (Cache Miss)")
    time.sleep(1)  # Simulates expensive calculation or latency
    return n * n


# 1. First call: Cache MISS (executes function body, takes ~0.2s)
print("Result 1:", slow_square(5))

# 2. Second call with SAME argument: Cache HIT (returns instantly from memory)
print("Result 2 (cached):", slow_square(5))

# 3. Third call with different argument: Cache MISS
print("Result 3:", slow_square(10))
print("Result 3:", slow_square(5))

# 4. Inspect cache statistics (hits, misses, maxsize, current size)
print("LRU Cache Stats:", slow_square.cache_info())
print(slow_square.cache_parameters())

nums = [4, 3, 5, 6]

# --- sorted() with custom key: Sorts in descending order via negation ---
print(sorted(nums, key=lambda n: -n))

# --- zip(): Combines multiple iterables element-wise into tuples ---
print(list(zip(["a", "b"], [1, 2], [5, 6])))  # [('a', 1, 5), ('b', 2, 6)]

# --- enumerate(): Yields (index, value) tuples; start=1 sets 1-based indexing ---
for i, v in enumerate(["x", "y"], start=1):
    print(i,v)
    # --- any() & all(): Short-circuiting boolean aggregations ---
    # any(): Returns True if AT LEAST ONE element satisfies condition
    # all(): Returns True ONLY IF ALL elements satisfy condition
    print(any(n > 7 for n in nums))
    print(all(n > 2 for n in nums))