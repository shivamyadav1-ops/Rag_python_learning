import sys
from pathlib import Path

# Ensure project root is in sys.path when invoked directly as a script
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.generator import generate_answer

question = "What is an embedding?"
context = [
    "An embedding is a numerical vector representation of text that captures semantic meaning."
]

print("Calling generator...", flush=True)

answer = generate_answer(question, context)

print("\nGenerated answer:", flush=True)
print(answer, flush=True)
print("\nGenerator test finished.", flush=True)
