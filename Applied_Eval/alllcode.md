# All Project Codebase

This document aggregates all source code, evaluation scripts, project configurations, and datasets for the **Applied Eval** project.

---

## Table of Contents

- [Project Configuration](#project-configuration)
  - [`pyproject.toml`](#pyprojecttoml)
  - [`requirements.txt`](#requirementstxt)
- [Source Code (`src/`)](#source-code-src)
  - [`src/applied_eval/__init__.py`](#srcapplied_eval__init__py)
  - [`src/ingest.py`](#srcingestpy)
  - [`src/retriever.py`](#srcretrieverpy)
- [Evaluations (`evals/`)](#evaluations-evals)
  - [`evals/judge.py`](#evalsjudgepy)
  - [`evals/load_goldens.py`](#evalsload_goldenspy)
  - [`evals/metrics.py`](#evalsmetricspy)
  - [`evals/retriever_eval.py`](#evalsretriever_evalpy)
  - [`evals/sweep.py`](#evalssweeppy)
- [Datasets (`goldens/`)](#datasets-goldens)
  - [`goldens/goldens.json`](#goldensgoldensjson)

---

## Project Configuration

### `pyproject.toml`

```toml
[project]
name = "applied-eval"
version = "0.1.0"
description = "Add your description here"
readme = "README.md"
authors = [
    { name = "Shivam Yadav", email = "shivam.yadav1@unthinkable.co" }
]
requires-python = ">=3.13"
dependencies = [
    "chromadb>=1.5.9",
    "deepeval>=4.2.8",
    "google-genai>=2.29.0",
    "langchain>=1.4.4",
    "langchain-chroma>=1.1.0",
    "langchain-core>=1.6.9",
    "langchain-huggingface>=1.2.3",
    "langchain-openai>=1.7.0",
    "langchain-text-splitters>=1.1.3",
    "openai>=3.29.0",
    "python-dotenv>=1.2.4",
    "sentence-transformers>=6.1.0",
]

[project.scripts]
applied-eval = "applied_eval:main"

[build-system]
requires = ["uv_build>=0.12.3,<0.13.0"]
build-backend = "uv_build"
```

---

### `requirements.txt`

```text
deepeval
langchain
langchain-text-splitters
langchain-chroma
langchain-openai
chromadb
openai
sentence-transformers
python-dotenv
```

---

## Source Code (`src/`)

### `src/applied_eval/__init__.py`

```python
def main() -> None:
    print("Hello from applied-eval!")
```

---

### `src/ingest.py`

```python
import re
from pathlib import Path 


from langchain_core.documents import Document 



TIMESTAMP_PATTERN=re.compile(r"[\[\(]?\b\d{1,2}:\d{2}(?::\d{2})?\b[\]\)]?")



def clean_transcript(text:str)->str:
    text=TIMESTAMP_PATTERN.sub(" ",text)  ## sub to replace something 
    text=re.sub(r"/s+"," ",text)


    return text.strip()



def load_transcripts(folder:str="data/transcript")->list[Document]:
    docs=[]
    for path in sorted(Path(folder).glob("*.txt")):
        raw=path.read_text(encoding="utf-8")

        docs.append(Document(
            page_content=clean_transcript(raw),
            metadata={"source":path.name},
        ))

    return docs



if  __name__=="__main__":
    docs=load_transcripts()
    print(f"Loaded {len(docs)} documents")
    for d in docs:
        print(f"- {d.metadata['source']}: {len(d.page_content)} chars")
        print(f" preview: {d.page_content[:]}...")
```

---

### `src/retriever.py`

```python
from pathlib import Path
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
next 

from src.ingest import load_transcripts

load_dotenv()



def chunk_documents(docs,chunk_size=750,chunk_overlap=100):
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
                                            )
    return splitter.split_documents(docs)



def build_vectorstore(
        chunk_size=750,
        chunk_overlap=100,
        embedding_model="BAAI/bge-small-en-v1.5",
        persist_root="chromadb"
):
    name=f"rag_{chunk_size}_{chunk_overlap}_{embedding_model.replace('/',"-")}"
    vectorstore=Chroma(
        collection_name=name,
        embedding_function=HuggingFaceEmbeddings(model=embedding_model),
        persist_directory=str(Path(persist_root)/name),
        collection_metadata={"hnsw:space":"cosine"},
    )

    if len(vectorstore.get()["ids"])==0:
        chunks=chunk_documents(load_transcripts(),chunk_size,chunk_overlap)
        vectorstore.add_documents(chunks)
        print(f"Built '{name}' with {len(chunks)} chunks")

    else:
        print(f"Loaded existing '{name}'")

    return vectorstore



def retrieve(vectorstore,query:str,k:int=5)->list[str]:
    results=vectorstore.similarity_search(query,k=k)
    return [doc.page_content for doc in results]


if __name__=="__main__":
    vs=build_vectorstore()
    question="What is the distance metric does chroma use by default"
    print(f"\nQ:{question} \n")
    for rank,(doc,dist) in enumerate(vs.similarity_search_with_score(question,k=3),start=1):
        print(f"# {rank} distance={dist:.3f} source={doc.metadata['source']}")
        print(f"{doc.page_content[:200]}...\n")
```

---

## Evaluations (`evals/`)

### `evals/judge.py`

```python
import os
import json
import time
import asyncio
from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI, RateLimitError
from deepeval.models import DeepEvalBaseLLM



load_dotenv()

BASE_URL="https://integrate.api.nvidia.com/v1"
MIN_INTERVAL=2.0   # seconds between calls, keeps us well under the free-tier request limit

class NvidiaJudge(DeepEvalBaseLLM):
    def __init__(self,model_name=None):
        self.model_name=model_name or os.getenv("NVIDIA_JUDGE_MODEL","nvidia/nemotron-3-super-120b-a12b")
        key=os.getenv("NVIDIA_API_KEY")
        if not key:
            raise ValueError("NVIDIA_API_KEY not found. Add it to .env")
        self.client=OpenAI(base_url=BASE_URL,api_key=key)
        self.aclient=AsyncOpenAI(base_url=BASE_URL,api_key=key)
        self._last=0.0
        self._lock=asyncio.Lock()

    def load_model(self):
        return self.client


    def _messages(self,prompt,schema):
        if schema:
            prompt=(prompt+"\n\nReturn ONLY a valid JSON object that matches this JSON schema. "
                    "No markdown, no extra text:\n"+json.dumps(schema.model_json_schema()))
        return [{"role":"user","content":prompt}]


    def _parse(self,text,schema):
        if not schema:
            return text
        start=text.find("{")
        end=text.rfind("}")
        return schema.model_validate_json(text[start:end+1])


    def _wait_sync(self):
        gap=MIN_INTERVAL-(time.monotonic()-self._last)
        if gap>0:
            time.sleep(gap)
        self._last=time.monotonic()


    async def _wait_async(self):
        async with self._lock:
            gap=MIN_INTERVAL-(time.monotonic()-self._last)
            if gap>0:
                await asyncio.sleep(gap)
            self._last=time.monotonic()


    def generate(self,prompt:str,schema=None):
        for attempt in range(4):
            self._wait_sync()
            try:
                resp=self.client.chat.completions.create(
                    model=self.model_name,messages=self._messages(prompt,schema),temperature=0
                )
                return self._parse(resp.choices[0].message.content,schema)
            except RateLimitError:
                if attempt<3:
                    time.sleep(30)
                    continue
                raise

    async def a_generate(self,prompt:str,schema=None):
        for attempt in range(4):
            await self._wait_async()
            try:
                resp=await self.aclient.chat.completions.create(
                    model=self.model_name,messages=self._messages(prompt,schema),temperature=0
                )
                return self._parse(resp.choices[0].message.content,schema)
            except RateLimitError:
                if attempt<3:
                    await asyncio.sleep(30)
                    continue
                raise

    def get_model_name(self):
        return self.model_name


if __name__=="__main__":
    print(NvidiaJudge().generate("Reply with exactly: judge ok"))
```

---

### `evals/load_goldens.py`

```python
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
```

---

### `evals/metrics.py`

```python
from deepeval.metrics import ContextualRecallMetric,ContextualPrecisionMetric
from evals.judge import NvidiaJudge

def get_retriever_metrics(threshold=0.5):
    judge=NvidiaJudge()
    return [
        ContextualRecallMetric(threshold=threshold,model=judge,include_reason=True, async_mode=False, verbose_mode=True),
        ContextualPrecisionMetric(threshold=threshold,model=judge,include_reason=True, async_mode=False, verbose_mode=True)
    ]
```

---

### `evals/retriever_eval.py`

```python
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.evaluate.configs import AsyncConfig

from src.retriever import build_vectorstore,retrieve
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
    totals=[]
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
```

---

### `evals/sweep.py`

```python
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
```

---

## Datasets (`goldens/`)

### `goldens/goldens.json`

```json
[
  {
    "input": "What is an embedding?",
    "expected_output": "An embedding is a list of floating point numbers, a vector, that represents the meaning of a piece of text. Texts with similar meaning end up with vectors that are close to each other.",
    "source": "01_embeddings_and_vector_search.txt"
  },
  {
    "input": "How many dimensions do text-embedding-3-small and text-embedding-3-large produce by default?",
    "expected_output": "text-embedding-3-small produces 1536 dimensions by default, and text-embedding-3-large produces 3072 dimensions.",
    "source": "01_embeddings_and_vector_search.txt"
  },
  {
    "input": "What do cosine similarity scores of 1, 0, and negative values mean?",
    "expected_output": "A score of 1 means the vectors point in the same direction, 0 means they are unrelated, and negative values mean they point in opposite directions.",
    "source": "01_embeddings_and_vector_search.txt"
  },
  {
    "input": "What distance metric does Chroma use by default, and how can you change it?",
    "expected_output": "By default Chroma uses squared L2 distance, not cosine similarity. To use cosine you must set it explicitly when you create the collection.",
    "source": "01_embeddings_and_vector_search.txt"
  },
  {
    "input": "What does HNSW stand for and how does it work?",
    "expected_output": "HNSW stands for Hierarchical Navigable Small World. It builds a layered graph where the top layers allow long jumps and the bottom layers allow precise local search.",
    "source": "01_embeddings_and_vector_search.txt"
  },
  {
    "input": "Why must the query be embedded with the same model that was used for the documents?",
    "expected_output": "If documents and queries are embedded with different models, their vectors live in different spaces, so the similarity scores are meaningless.",
    "source": "01_embeddings_and_vector_search.txt"
  },
  {
    "input": "Why do we split documents into chunks before embedding them?",
    "expected_output": "Embedding models have a maximum input length, so very long documents cannot be embedded in one piece. Also, a single vector for a whole document would blur together many different topics.",
    "source": "02_chunking_strategies.txt"
  },
  {
    "input": "What is chunk overlap used for?",
    "expected_output": "Chunk overlap protects against an important sentence being cut in half at a chunk boundary. The end of one chunk is repeated at the start of the next chunk.",
    "source": "02_chunking_strategies.txt"
  },
  {
    "input": "In what unit is chunk size measured by default in LangChain text splitters?",
    "expected_output": "Chunk size is measured in characters by default, not tokens.",
    "source": "02_chunking_strategies.txt"
  },
  {
    "input": "In what order does the RecursiveCharacterTextSplitter try its separators?",
    "expected_output": "It first tries double newlines, which usually mark paragraphs. If chunks are still too big it falls back to single newlines, then spaces, and finally individual characters.",
    "source": "02_chunking_strategies.txt"
  },
  {
    "input": "What are the downsides of semantic chunking?",
    "expected_output": "Semantic chunking is slower and costs more, because the text must be embedded during the splitting process in order to detect where the topic changes.",
    "source": "02_chunking_strategies.txt"
  },
  {
    "input": "Why should the retriever and the generator be evaluated separately?",
    "expected_output": "If only the final answer is checked, you cannot tell whether the retriever failed to find the right information or the generator ignored good information. Component-level testing shows exactly where to fix things.",
    "source": "03_rag_evaluation_metrics.txt"
  },
  {
    "input": "What is the problem with mapping each question to a document ID when testing the retriever?",
    "expected_output": "It is brittle. If you change the chunk size, the chunks change and the IDs no longer match, so the test dataset becomes useless.",
    "source": "03_rag_evaluation_metrics.txt"
  },
  {
    "input": "What does Contextual Recall measure and how is it scored?",
    "expected_output": "Contextual Recall measures whether the retrieved context contains all the information needed to produce the ideal answer. The judge breaks the ideal answer into individual claims, checks whether each claim is supported by the retrieved context, and the score is the fraction of supported claims.",
    "source": "03_rag_evaluation_metrics.txt"
  },
  {
    "input": "What does Contextual Precision measure?",
    "expected_output": "Contextual Precision measures whether relevant chunks are ranked above irrelevant ones. It is rank aware: the score is high if the useful chunk appears first and drops if it is buried below irrelevant chunks.",
    "source": "03_rag_evaluation_metrics.txt"
  },
  {
    "input": "Which fields of an LLMTestCase are filled in for retriever evaluation?",
    "expected_output": "The input, which is the question, the expected output, which is the ideal answer, and the retrieval context, which is the list of chunks returned by the retriever.",
    "source": "03_rag_evaluation_metrics.txt"
  },
  {
    "input": "What is the default threshold for a DeepEval metric and what does it decide?",
    "expected_output": "The default threshold is 0.5. A test case passes a metric only if its score is at or above the threshold.",
    "source": "03_rag_evaluation_metrics.txt"
  },
  {
    "input": "How does a cross-encoder re-ranker fit into the retrieval pipeline?",
    "expected_output": "You retrieve more candidates than you need, such as the top 20, then re-score each one against the question with a cross-encoder and keep only the best few.",
    "source": "03_rag_evaluation_metrics.txt"
  },
  {
    "input": "What does it mean if Contextual Recall rises but Contextual Precision falls after a change?",
    "expected_output": "It means you are retrieving more of the right information but ranking it poorly, which is exactly the situation a re-ranker is designed to fix.",
    "source": "03_rag_evaluation_metrics.txt"
  },
  {
    "input": "How big should the golden dataset be at first, and why?",
    "expected_output": "Keep it small but high quality, around twenty to fifty questions, because judge metrics call an LLM many times and therefore cost money and time.",
    "source": "03_rag_evaluation_metrics.txt"
  }
]
```
