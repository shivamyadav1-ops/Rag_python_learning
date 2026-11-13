import sys
from pathlib import Path

# Ensure project root is in sys.path when invoked directly as a script
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from evals.judge import NvidiaJudge

def get_retriever_metrics(threshold=0.5):
    judge=NvidiaJudge()
    return [
        ContextualRecallMetric(threshold=threshold,model=judge,include_reason=True, async_mode=False, verbose_mode=True),
        ContextualPrecisionMetric(threshold=threshold,model=judge,include_reason=True, async_mode=False, verbose_mode=True)
    ]