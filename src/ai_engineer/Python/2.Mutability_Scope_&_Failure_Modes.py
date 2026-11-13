# ==============================================================================
# 1. MUTABILITY & OBJECT REFERENCES
# ==============================================================================
# In Python, variables are names (labels) bound to objects in memory.
# Assignment (b = a) does NOT create a copy; it binds 'b' to the same object.

import copy
import time
from contextlib import contextmanager

# Import build_index from our mini indexer for context manager demonstration
from Mini_document_indexer import build_index

a = [1, 2, 3]       # 'a' references a mutable list in memory
b = a               # 'b' points to the EXACT SAME list as 'a' (same memory id)
b.append(4)         # Modifying via 'b' also modifies 'a'
print("a after b.append(4):", a)  # Output: [1, 2, 3, 4]
print("Are a and b the same object?", a is b)  # True (id(a) == id(b))

# Self-referential / recursive list trap:
# If you append 'a' into 'a' (or into 'b' when b is a), it creates a circular reference:
# b.append(a)       # list contains itself -> [1, 2, 3, 4, [...]]


# ==============================================================================
# 2. SHALLOW COPY VS. DEEP COPY
# ==============================================================================
original = [[1, 2], [3, 4]]

# --- Shallow Copies (3 ways to do it) ---
shallow1 = original.copy()  # Method 1: .copy()
shallow2 = original[:]      # Method 2: Slicing full range [:]
shallow3 = list(original)   # Method 3: list() constructor

# In a shallow copy, the OUTER list is new, but INNER lists are still shared!
shallow1[0].append(99)
print("Original after mutating inner list of shallow copy:", original)  # [[1, 2, 99], [3, 4]]

# --- Deep Copy ---
# Recursively duplicates the outer container AND all nested mutable objects.
deep = copy.deepcopy(original)
deep[0].append(100)
print("Original after mutating deep copy:", original)  # Unaffected! [[1, 2, 99], [3, 4]]
print("Deep copy content:", deep)                     # [[1, 2, 99, 100], [3, 4]]


# ==============================================================================
# 3. IMMUTABILITY (Strings, Integers, Tuples)
# ==============================================================================
# Strings and integers cannot be modified in-place; any update creates a NEW object.
x = "hello"         # 'x' points to string object "hello"
y = x               # 'y' initially points to the same string object
y += "world"        # Strings are immutable -> creates a BRAND NEW string "helloworld"

print("x (original immutable string):", x)  # "hello" (unchanged!)
print("y (newly allocated string):", y)      # "helloworld"


# ==============================================================================
# 4. PYTHON FAILURE MODE: MUTABLE DEFAULT ARGUMENTS
# ==============================================================================
# ⚠️ THE GOTCHA:
# Default arguments are evaluated ONCE at function definition time, NOT at each call!
# If you use a mutable default like `tags: list = []`, all calls without the argument
# will mutate and share the SAME list in memory across the entire program runtime.

# def buggy_add_tag(tag: str, tags: list = []) -> list:  # ❌ DANGEROUS!
#     tags.append(tag)
#     return tags

# ✅ THE IDIOMATIC FIX:
# Use `None` as default, then initialize a fresh list inside the function body.
def add_tag(tag: str, tags: list | None = None) -> list:
    if tags is None:         # Check if caller omitted the argument
        tags = []            # Create a brand new list unique to this function call
    tags.append(tag)         # Safe to mutate
    return tags

print("Call 1:", add_tag("ai"))  # ['ai']
print("Call 2:", add_tag("ml"))  # ['ml'] (Independent list, NOT ['ai', 'ml']!)


# ==============================================================================
# 5. VARIABLE SCOPE: THE LEGB RULE & SCOPE MODIFIERS
# ==============================================================================
# Python searches for variables in this strict order:
# 1. Local (L): Inside the current function
# 2. Enclosing (E): In outer enclosing functions (for nested functions/closures)
# 3. Global (G): Module-level variables defined at the top level of the file
# 4. Built-in (B): Python built-in names (e.g., len, print, range)

x = "global"        # Global scope (G)

def outer():
    x = "enclosing" # Enclosing scope (E) for inner()

    def inner():
        x = "local" # Local scope (L) inside inner()
        print("Inside inner():", x)   # Resolves to Local -> prints 'local'

    inner()
    print("Inside outer():", x)       # Resolves to Enclosing -> prints 'enclosing'

outer()
print("Module level:", x)             # Resolves to Global -> prints 'global'


# --- global keyword: Rebinding module-level variables inside a function ---
count = 0

def increment():
    global count     # Declares that 'count' refers to the global module-level variable
    count += 1       # Without 'global', this raises UnboundLocalError

increment()
print("Global count after increment():", count)  # 1


# --- nonlocal keyword & Closures: Modifying state in enclosing function ---
# A closure is an inner function that remembers and accesses variables from its enclosing scope.
def make_counter():
    n = 0            # Enclosing scope variable
    def tick():
        nonlocal n   # Tells Python to modify 'n' from outer enclosing function (not create a local 'n')
        n += 1
        return n
    return tick      # Returns the inner function object with state attached

counter = make_counter()
print("Counter call 1:", counter())  # 1
print("Counter call 2:", counter())  # 2
print("Counter call 3:", counter())  # 3


# ==============================================================================
# 6. EXCEPTION HANDLING & CUSTOM EXCEPTIONS
# ==============================================================================
# try: Block of code to monitor for exceptions
# except: Catches and handles specific exception types
# else: Runs ONLY if no exceptions were raised in the try block
# finally: ALWAYS runs (used for cleanup, releasing locks, closing files)

try:
    result = int("abc")               # Raises ValueError
except ValueError as e:
    print(f"Bad input caught: {e}")   # Handled gracefully
except (TypeError, KeyError) as e:
    print(f"Type or key error: {e}")  # Can catch multiple exceptions with a tuple
else:
    print("No error occurred")
finally:
    print("Finally block: Always executes regardless of success or error")


# --- Raising built-in exceptions for input validation ---
def get_user(user_id: int) -> dict:
    if user_id <= 0:
        raise ValueError(f"ID must be positive, got {user_id}")
    return {"id": user_id}

try:
    get_user(-22)
except ValueError as e:
    print(f"Validation Error caught: {e}")


# --- Custom Exception Classes ---
# Inherit from Exception to create domain-specific application errors
class APIError(Exception):
    """Raised when an external API call or rate-limit fails."""
    def __init__(self, status: int, message: str) -> None:
        self.status = status
        super().__init__(f"[{status}] {message}")

try:
    raise APIError(429, "Rate Limit Exceeded")
except APIError as e:
    print(f"Custom APIError caught: {e} (Status: {e.status})")


# ==============================================================================
# 7. CONTEXT MANAGERS (`with` statement & @contextmanager)
# ==============================================================================
# Context managers guarantee resource allocation and deallocation (e.g., closing files).
# They automatically invoke __enter__() and __exit__() even if an error is raised.

# --- Built-in File Context Managers ---
with open("data.txt", "w") as f:
    f.write("Hi, I am Shivam.")

# Multiple context managers in a single 'with' statement
with open("data.txt") as src, open("out.txt", "w") as dst:
    dst.write(src.read())

with open("out.txt", "r") as f:
    print("File read output:", f.readlines())


# --- Custom Context Manager via @contextmanager generator ---
@contextmanager
def timer(label: str):
    """Measures and logs elapsed execution time for a block of code."""
    start = time.perf_counter()  # Code before yield runs on __enter__
    try:
        yield                    # Yield control to the body of the `with` block
    finally:
        # Code in finally runs on __exit__, even if the with-block crashes!
        elapsed = time.perf_counter() - start
        print(f"[{label}] Elapsed: {elapsed:.4f}s")


DOCS = [
    "Python is great for AI engineering",
    "AI engineering needs clean Python",
    "Generators make streaming easy",
    "Clean code beats clever code"
]

with timer("build_index"):
    index = build_index(DOCS)
    print("Indexed total words:", len(index))
