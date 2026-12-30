"""Finds the policy sections that fit a question. Four ways: words, bm25, vector, hybrid."""
import json, os, re

import chromadb
from rank_bm25 import BM25Okapi

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)

DOCUMENTS = load("sample_policies.json")
EMBED_NAME = "gemini-embedding-001"      # the model behind llm.embed(). Documents and questions must use the same one

# ---------------------------------------------------------------- words
def word_list(text):
    return re.findall(r"\w+", text.lower())

# Very common words say nothing about the topic, so BM25 does not count them
COMMON = set("a an the is are was i my me to of in on for and or do does can how what when it be at if with have".split())

def bm25_words(text):
    return [w for w in word_list(text) if w not in COMMON]

# ---------------------------------------------------------------- the index
def make_index(llm, documents=DOCUMENTS, name="policies", folder=None):
    """Everything that a search needs, in one dictionary.
    folder=None keeps Chroma in memory. A folder name keeps it on disk."""
    if folder:
        client = chromadb.PersistentClient(path=folder, settings=chromadb.Settings(anonymized_telemetry=False))
    else:
        client = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    # The name of the embedding model is part of the collection name, so vectors of two models never mix
    collection = client.get_or_create_collection(name + "_" + EMBED_NAME, embedding_function=None,
                                                 metadata={"hnsw:space": "cosine"})
    ids = [d["id"] for d in documents]
    texts = [d["text"] for d in documents]

    # Embed only if something is new or changed. A saved folder then costs no request
    saved = collection.get()
    if dict(zip(saved["ids"], saved["documents"])) != dict(zip(ids, texts)):
        if saved["ids"]:
            collection.delete(ids=saved["ids"])
        # the metadata: the group of the rule (HOS, ROT, DRS) and its title
        info = [{"group": d["id"].split("-")[0], "title": d["text"].split(":")[0]} for d in documents]
        collection.add(ids=ids, documents=texts, metadatas=info, embeddings=llm.embed(texts))

    one = collection.get(limit=1, include=["embeddings"])
    return {
        "llm": llm,
        "documents": {d["id"]: d for d in documents},
        "ids": ids,
        "bm25": BM25Okapi([bm25_words(t) for t in texts]),
        "collection": collection,
        "dimensions": len(one["embeddings"][0]),
        "vectors": {},                    # the vectors of questions that we already asked
    }

# ---------------------------------------------------------------- the four searches. Each one returns ids, best first
def best(index, points, k):
    order = sorted(range(len(points)), key=lambda i: -points[i])
    return [index["ids"][i] for i in order[:k] if points[i] > 0]

def words_search(index, text, k):
    """The original search: count the equal words."""
    question = set(word_list(text))
    return best(index, [len(question & set(word_list(d["text"]))) for d in index["documents"].values()], k)

def bm25_search(index, text, k):
    """Equal words again, but a rare word counts more and a long section has no advantage."""
    return best(index, index["bm25"].get_scores(bm25_words(text)), k)

def vector_search(index, text, k):
    """Compare the meaning: the sections whose vectors are closest to the vector of the question."""
    if text not in index["vectors"]:
        index["vectors"][text] = index["llm"].embed([text])[0]
    question = index["vectors"][text]
    if len(question) != index["dimensions"]:
        raise ValueError("The question and the documents were embedded with different models.")
    found = index["collection"].query(query_embeddings=[question], n_results=min(k, len(index["ids"])))
    return found["ids"][0]

def rrf(rankings, constant=60):
    """Reciprocal Rank Fusion: each list gives 1 / (60 + rank) points to each id. Then we add the points."""
    points = {}
    for ranking in rankings:
        for rank, id in enumerate(ranking, 1):
            points[id] = points.get(id, 0) + 1 / (constant + rank)
    return points

def hybrid_search(index, text, k, candidates=10):
    points = rrf([bm25_search(index, text, candidates), vector_search(index, text, candidates)])
    return sorted(points, key=lambda id: -points[id])[:k]

SEARCHES = {"words": words_search, "bm25": bm25_search, "vector": vector_search, "hybrid": hybrid_search}

def search(index, text, how, k):
    """The k best sections, each one with its id and its text."""
    return [index["documents"][id] for id in SEARCHES[how](index, text, k)]
