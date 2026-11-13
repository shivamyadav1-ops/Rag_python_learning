import sys
from pathlib import Path

# Ensure project root is in sys.path when invoked directly as a script
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from deepeval.evaluate import evaluate, AsyncConfig
from deepeval.test_case import LLMTestCase

from src.retriever import build_vectorstore, retrieve
from evals.load_goldens import load_goldens
from evals.metrics import get_retriever_metrics


def build_test_cases(vectorstore,goldens,k=5):
    cases=[]
    for g in goldens:

        cases.append(LLMTestCase(
            input=g["input"],
            actual_output="N/A (retriever-only evaluation)",
            expected_output=g["expected_output"],
            retrieval_context=retrieve(vectorstore,g["input"],k=k)
        ))
    return cases



def summarize(result):
    totals={}
    for tr in result.test_results:
        for m in tr.metrics_data:
            if m.score is not None:
                totals.setdefault(m.name,[]).append(m.score)
    return {name:round(sum(v)/len(v),3) for name,v in totals.items()}


def run_retriever_eval(chunk_size=750,chunk_overlap=100,k=5,limit=None):
    vs=build_vectorstore(chunk_size=chunk_size,chunk_overlap=chunk_overlap)
    goldens=load_goldens()
    if limit:
        goldens=goldens[::max(1,len(goldens)//limit)][:limit]
    cases=build_test_cases(vs,goldens,k=k)
    result= evaluate(test_cases=cases,metrics=get_retriever_metrics(),async_config=AsyncConfig(run_async=False))
    return summarize(result)    

if __name__=="__main__":
    print(run_retriever_eval(limit=5))