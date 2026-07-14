from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate


class RAGChain:
    def __init__(self, llm, retriever, reranker, memory, router):
        self.llm = llm
        self.retriever = retriever
        self.reranker = reranker
        self.memory = memory
        self.router = router

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的招聘知识库问答助手。请基于以下参考资料回答用户的问题。

对话历史：
{history}

参考资料：
{context}

要求：只基于参考资料回答，不编造信息，如果参考资料中没有则明确告知。"""),
            ("human", "{question}")
        ])

        self.reject_prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个专业的招聘知识库问答助手。用户的问题不在知识库范围内，请友好地告知用户，并建议咨询HR部门。"),
            ("human", "{question}")
        ])

    def query(self, question: str) -> dict:
        # 1. 路由
        try:
            route_result = self.router.route(question)
            print(f"[路由结果] {route_result}")
        except Exception as e:
            print(f"[路由失败] {e}")
            return {
                'answer': "抱歉，系统暂时无法处理您的问题，请稍后再试。",
                'source': 'error',
                'intent': 'unknown',
                'confidence': 0.0
            }

        can_answer = route_result.get('can_answer', False)
        intent = route_result.get('intent', 'out_of_kb')
        confidence = route_result.get('confidence', 0.0)

        print(f"[解析后] can_answer={can_answer}, intent={intent}, confidence={confidence}")

        # 2. 拒答判断
        if not can_answer:
            reject_response = self.llm.invoke(self.reject_prompt.format_messages(question=question))
            return {
                'answer': reject_response.content,
                'source': 'reject',
                'intent': intent,
                'confidence': confidence
            }

        # 3. 检索
        docs = self.retriever.hybrid_search(question)
        print(f"[检索] 检索到 {len(docs)} 个文档")

        # 4. 重排序
        if self.reranker and len(docs) > 0:
            docs = self.reranker.rerank(question, docs)
            print(f"[重排序] 重排序后保留 {len(docs)} 个文档")

        # 5. 无文档
        if not docs:
            return {
                'answer': "抱歉，知识库中没有找到与您问题相关的信息。建议咨询HR部门。",
                'source': 'no_docs',
                'intent': intent,
                'confidence': confidence
            }

        # 6. 生成回答
        context = "\n\n---\n\n".join([doc.page_content for doc in docs])
        history = self.memory.get_messages()
        history_str = "\n".join([f"{msg.type}: {msg.content}" for msg in history[-5:]])

        messages = self.prompt.format_messages(
            history=history_str,
            context=context,
            question=question
        )
        response = self.llm.invoke(messages)

        return {
            'answer': response.content,
            'source': 'rag',
            'intent': intent,
            'confidence': confidence,
            'documents': docs
        }