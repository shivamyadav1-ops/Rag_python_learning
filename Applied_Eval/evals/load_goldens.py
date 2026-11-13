import json
from pathlib import Path

def load_goldens(path="goldens/goldens.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))



if __name__=="__main__":
    goldens=load_goldens()
    print(f"Loaded {len(goldens)} goldens")
    for g in goldens[:3]:
        print(f"Q: {g['input']}")
        print(f"A: {g['expected_output']}\n")