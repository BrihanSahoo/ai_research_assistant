
from vectorstore import vectorstore
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from config import reranker


# ---------------------------------
# 1. Semantic Retriever
# ---------------------------------

semantic_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 10}
)


# ---------------------------------
# 2. Load documents for BM25
# ---------------------------------

data = vectorstore.get(
    include=["documents", "metadatas"]
)

documents = [
    Document(
        page_content=doc,
        metadata=metadata or {}
    )
    for doc, metadata in zip(
        data["documents"],
        data["metadatas"]
    )
]


# ---------------------------------
# 3. BM25 Retriever
# ---------------------------------

bm25_retriever = BM25Retriever.from_documents(
    documents
)

bm25_retriever.k = 10


# ---------------------------------
# 4. Reciprocal Rank Fusion
# ---------------------------------

def rrf_function(results, k=60):

    scores = {}
    doc_map = {}

    for result_list in results:

        for rank, doc in enumerate(
            result_list,
            start=1
        ):

            doc_id = doc.metadata.get(
                "id",
                doc.page_content
            )

            if doc_id not in scores:
                scores[doc_id] = 0
                doc_map[doc_id] = doc

            # Correct RRF formula
            scores[doc_id] += 1 / (k + rank)

    ranked_docs = sorted(
        scores.keys(),
        key=lambda x: scores[x],
        reverse=True
    )

    return [
        doc_map[doc_id]
        for doc_id in ranked_docs
    ]


# ---------------------------------
# 5. Cross Encoder Reranking
# ---------------------------------

def rerank_documents(
    query,
    documents,
    top_n=5
):

    if not documents:
        return []

    pairs = [
        (query, doc.page_content)
        for doc in documents
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        doc for doc, score in ranked[:top_n]
    ]
