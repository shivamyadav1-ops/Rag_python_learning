import sys
from pathlib import Path

# Ensure project root is in sys.path when invoked directly as a script
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from evals.retriever_eval import run_retriever_eval


CONFIGS=[
    {"chunk_size":400,"chunk_overlap":50},
    {"chunk_size":750,"chunk_overlap":100},    # baseline
    {"chunk_size":1200,"chunk_overlap":150}
    ]


if __name__=="__main__":
    rows=[]
    for cfg in CONFIGS:
        print(f"\n===RUNNING {cfg}====")
        scores=run_retriever_eval(limit=10,**cfg)
        rows.append((cfg,scores))
    print("\n\n RESULTS")
    print(f"{'chunk/overlap':<16}{'recall':<10}{'precision':<10}")
    for cfg,s in rows:
        label=f"{cfg['chunk_size']}/{cfg['chunk_overlap']}"
        print(f"{label:<16}{s.get('Contextual Recall','-'):<10}{s.get('Contextual Precision','-'):<10}")
