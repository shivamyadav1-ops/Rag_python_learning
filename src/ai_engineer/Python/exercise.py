# ==============================================================================
# PYTHON EXERCISES: FIXING COMMON FAILURE MODES & BUGS
# ==============================================================================

# ------------------------------------------------------------------------------
# Exercise 1: Global State Modification
# ------------------------------------------------------------------------------
# ❌ BUG: Attempting `total += n` without `global total` raises UnboundLocalError
# because Python treats any variable assigned inside a function as local by default.
# ✅ FIX: Declare `global total` before mutating it.
total = 0

def add_to_total(n: int) -> None:
    """Adds 'n' to the global total accumulator."""
    global total
    total += n


# ------------------------------------------------------------------------------
# Exercise 2: Mutable Default Argument Bug
# ------------------------------------------------------------------------------
# ❌ BUG: `def make_adder(values: list = [])` shares ONE list across all calls.
# ✅ FIX: Set default to `None` and instantiate a fresh list inside if None.
def make_adder(values: list | None = None) -> list[int]:
    """Appends 1 to the provided list, or creates a new list if None."""
    if values is None:
        values = []
    values.append(1)
    return values


# ------------------------------------------------------------------------------
# Exercise 3: Resource Leaks & Context Managers
# ---------------------------b---------------------------------------------------
# ❌ BUG: `f = open(path); data = f.read(); f.close()` leaves file open if an error occurs.
# ✅ FIX: Use `with open(path) as f:` to guarantee proper closure even during errors.
def read_file(path: str) -> str:
    """Safely reads the entire contents of a file using a context manager."""
    with open(path) as f:
        return f.read()


# ------------------------------------------------------------------------------
# Exercise 4: Graceful Error Handling & Type Conversion
# ------------------------------------------------------------------------------
# ❌ BUG: Raw `int(item)` crashes the whole program with ValueError on malformed inputs.
# ✅ FIX: Wrap parsing inside `try...except ValueError` to handle or log invalid items.
def parse_ids(raw: list[str]) -> list[int]:
    """Parses numeric string IDs into integers, ignoring or handling invalid tokens."""
    results = []
    for item in raw:
        try:
            results.append(int(item))
        except ValueError as e:
            # Can log, skip, or re-raise with custom context
            print(f"Skipping invalid id '{item}': {e}")
    return results


# ------------------------------------------------------------------------------
# Exercise 5: Filtering and Transforming Sequences
# ------------------------------------------------------------------------------
# ❌ BUG: Redundant nested ternary `n * 2 if n % 2 == 0 else n` inside `if n % 2 == 0:`.
# ✅ FIX: Use a clean list comprehension: `[n * 2 for n in nums if n % 2 == 0]`
def double_evens(nums: list[int]) -> list[int]:
    """Filters even numbers and doubles them."""
    return [n * 2 for n in nums if n % 2 == 0]


# ==============================================================================
# VERIFICATION & TEST RUNNER
# ==============================================================================
if __name__ == "__main__":
    print("--- 1. Testing add_to_total ---")
    add_to_total(10)
    add_to_total(25)
    print("Total accumulated:", total)  # 35

    print("\n--- 2. Testing make_adder (independent calls) ---")
    first_call = make_adder()
    second_call = make_adder()
    print("Call 1 list:", first_call)    # [1]
    print("Call 2 list:", second_call)   # [1] (independent, not [1, 1]!)

    print("\n--- 3. Testing read_file ---")
    content = read_file("data.txt")
    print(f"Read {len(content)} characters from 'data.txt': {content.strip()!r}")

    print("\n--- 4. Testing parse_ids ---")
    raw_data = ["101", "204", "invalid_id", "305"]
    parsed = parse_ids(raw_data)
    print("Successfully parsed IDs:", parsed)  # [101, 204, 305]

    print("\n--- 5. Testing double_evens ---")
    numbers = [1, 2, 3, 4, 5, 6]
    doubled = double_evens(numbers)
    print(f"Input: {numbers} -> Doubled Evens: {doubled}")  # [4, 8, 12]