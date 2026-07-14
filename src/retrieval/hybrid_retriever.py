from typing import List
from langchain.schema import Document
from rank_bm25 import BM25Okapi
import jieba


class HybridRetriever:
    def __init__(self, vector_retriever, top_k: int = 20):
        self.vector_retriever = vector_retriever
        self.top_k = top_k
        self.bm25_index = None
        self.documents = []

    def build_bm25_index(self, documents: List[Document]):
        self.documents = documents
        tokenized_corpus = [self._tokenize(doc.page_content) for doc in documents]
        self.bm25_index = BM25Okapi(tokenized_corpus)

    def _tokenize(self, text: str) -> List[str]:
        return list(jieba.cut(text))

    def hybrid_search(self, query: str) -> List[Document]:
        vector_docs = self.vector_retriever.invoke(query)
        vector_scores = {doc.page_content: 1.0 / (i + 1) for i, doc in enumerate(vector_docs)}

        if self.bm25_index:
            tokenized_query = self._tokenize(query)
            bm25_scores = self.bm25_index.get_scores(tokenized_query)
            bm25_results = sorted(
                [(self.documents[i], score) for i, score in enumerate(bm25_scores) if score > 0],
                key=lambda x: x[1], reverse=True
            )[:self.top_k]
            bm25_dict = {doc.page_content: 1.0 / (i + 1) for i, (doc, _) in enumerate(bm25_results)}

            combined = {}
            for doc in vector_docs[:self.top_k]:
                combined[doc.page_content] = vector_scores.get(doc.page_content, 0)
            for doc, _ in bm25_results:
                combined[doc.page_content] = combined.get(doc.page_content, 0) + bm25_dict.get(doc.page_content, 0)

            sorted_docs = sorted(combined.items(), key=lambda x: x[1], reverse=True)
            result_docs = []
            for content, _ in sorted_docs[:self.top_k]:
                for doc in self.documents:
                    if doc.page_content == content:
                        result_docs.append(doc)
                        break
            return result_docs
        return vector_docs[:self.top_k]