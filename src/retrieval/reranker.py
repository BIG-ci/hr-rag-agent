from typing import List
from langchain.schema import Document


class Reranker:
    def __init__(self, model_name: str = None, top_n: int = 5):
        self.top_n = top_n
        print("⚠️ 重排序器已禁用（因为网络问题），将直接使用检索结果。")

    def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        # 直接返回前 top_n 个文档（或全部）
        return documents[:self.top_n]