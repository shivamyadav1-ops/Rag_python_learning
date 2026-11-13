from sympy.core.cache import CACHE
from streamlit.runtime.caching import CACHE_DATA_MESSAGE_REPLAY_CTX
from chromadb.base_types import Vector
import time 
import uuid 



import chromadb
from sentence_transformers import SentenceTransformer


MODEL_NAME='BAAI/bge-small-en-v1.5'


client=chromadb.PersistentClient(path="semantic_cache_db")

collection=client.get_or_create_collection(name="semantic_answer",metadata={
    "hnsw:space":"cosine"
})


embedding_model = SentenceTransformer(MODEL_NAME)

# Initial experiment, not a universal threshold.
SIMILARITY_THRESHOLD = 0.88
CACHE_TTL_SECONDS = 3600  # 1 hour


def embed_query(question:str)->list[float]:
    vector=embedding_model.encode(question,normalize_embeddings=True)
    return vector.tolist()


def get_cached_answer(question:str):
    vector=embed_query(question)


    results=collection.query(query_embeddings=[vector],
    n_results=1,
    include=["metadta","distances"]   
    )


    if not results["ids"][0]:
        return None,None


    distance=results["distances"][0][0]
    metadata=results["metadatas"][0][0]

    similarity=1.0-distance

    if similarity<SIMILARITY_THRESHOLD:
        return None


    age=time.now()-metadata["created_at"]



    if age>CACHE_TTL_SECONDS:
        collection.delete(ids=[results["ids"][0][0]])
        return None


    return {
        "answer":metadata["answer"],
        "similarity":similarity,
        "cache_hit":True
    }



def save_cached_answer(question:str,answer:str):
    vector=embed_query(question)
    collection.add(
        ids=[str(uuid.uuid4())]
        metadatas=[
            {
                "question":question,
                "answer":answer,
                "created_at":time.time()
            }
        ]
        embeddings=[vector]
    )

    



    