import sys
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path when invoked directly as a script
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.generator import generate_answer
from src.retriever import build_vectorstore, retrieve 

def run_rag(question:str,vectorstore=None,k:int=5)->dict[str,Any]:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    if vectorstore is None:
        vectorstore=build_vectorstore()


    retrieved_chunks=retrieve(
            vectorstore=vectorstore,
            query=question,
            k=k
        )

    answer=generate_answer(question=question,context=retrieved_chunks,)

    return {
            "question":question,
            "retrieved_chunks":retrieved_chunks,
            "answer":answer
        }

def main():
    print("Building/loading vector store...")

    vectorstore=build_vectorstore()
    question=input("Ask a question about the transcripts: ").strip()

    if not question:
        print("Please Enter a question")
        return 


    print("\n Retrieving relevant chunks...")
    result=run_rag(question,vectorstore=vectorstore)


    print("\n"+"="*60)
    print("QUESTION")
    print(result["question"])

    print("\nRETRIEVED CONTEXT")
    for i, chunk in enumerate(result["retrieved_chunks"], start=1):
        print(f"\n--- Chunk {i} ---")
        print(chunk)

    print("\nGENERATED ANSWER")
    print(result["answer"])
    print("=" * 60)


if __name__ == "__main__":
    main()