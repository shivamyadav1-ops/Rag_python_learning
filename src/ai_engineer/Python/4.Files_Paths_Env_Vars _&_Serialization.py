from pathlib import Path

base=Path('.')
data=base/"out.txt"
home=Path.home()
cwd=Path.cwd()

# vectors=data/'chunks.vecs'
# metadata=data/'chunks.meta'
print(data.stem)
print(data.suffix)
print(data.name)



p=Path("note.txt")
p.write_text("Hi i am shivam")
p.read_text()
p.write_bytes(b'\x00\x01\x03\xff')
print(p.read_bytes())



list(Path(".").glob("*.py"))
print(list(Path(".").rglob("*.py")))




import json

data = {
    "model": "gpt-4",
    "chunks": [{"id": 1, "text": "hello"}, {"id": 2, "text": "world"}],
    "score": 0.95
}

# dict → JSON string
raw = json.dumps(data, indent=2)
print(raw)

# dict → JSON file
with open("output.json", "w") as f:
    json.dump(data, f, indent=2)

# JSON file → dict
with open("output.json") as f:
    loaded = json.load(f)

# JSON string → dict
loaded = json.loads('{"model": "gpt-4"}')

# Tip: Pydantic objects → JSON
from pydantic import BaseModel
class Config(BaseModel):
    model: str
    top_k: int = 5

cfg = Config(model="gpt-4")
cfg.model_dump_json()                    # '{"model":"gpt-4","top_k":5}'
Config.model_validate_json('{"model":"gpt-4"}')  # parse back


import csv

rows = [
    {"id": 1, "text": "hello", "score": 0.9},
    {"id": 2, "text": "world", "score": 0.7},
]

# Write
with open("chunks.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "text", "score"])
    writer.writeheader()
    writer.writerows(rows)

# Read
with open("chunks.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        print(row)   # OrderedDict → treat as regular dict
        # {'id': '1', 'text': 'hello', 'score': '0.9'}
        # ⚠️ all values are strings — cast manually
        print(int(row["id"]), float(row["score"]))