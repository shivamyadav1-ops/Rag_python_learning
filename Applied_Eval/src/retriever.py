import sys
from pathlib import Path

# Ensure project root is in sys.path when invoked directly as a script
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingest import load_transcripts, save_chunks_to_json

load_dotenv()



def chunk_documents(
    docs,
    chunk_size=750,
    chunk_overlap=100,
    save_json=True,
    json_path="data/chunks.json",
):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n### ", "\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    if save_json and chunks:
        save_chunks_to_json(chunks, output_path=json_path)
    return chunks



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
