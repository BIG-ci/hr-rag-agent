#!/usr/bin/env python
import os
import yaml
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter

from src.ingestion.document_loader import DocumentLoader
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.memory.window_memory import WindowMemory
from src.router.intent_router import IntentRouter
from src.generation.rag_chain import RAGChain


def build_knowledge_base(config):
    print("[开始] 开始构建招聘知识库...")
    loader = DocumentLoader(config['paths']['data_dir'])
    docs = loader.load_all()
    print(f"[文档] 共加载 {len(docs)} 个文档片段")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config['chunking']['chunk_size'],
        chunk_overlap=config['chunking']['chunk_overlap'],
    )
    chunks = splitter.split_documents(docs)
    print(f"[切分] 切分为 {len(chunks)} 个chunk")

    os.environ["OLLAMA_BASE_URL"] = config['ollama']['base_url']
    embeddings = OllamaEmbeddings(model=config['ollama']['embedding_model'])

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=config['paths']['persist_dir'],
        collection_name=config['retrieval']['collection_name'],
    )
    print(f"[完成] 知识库构建完成，共 {len(chunks)} 个片段")
    return vector_store, chunks


def main():
    with open('config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    os.environ["OLLAMA_BASE_URL"] = config['ollama']['base_url']

    llm = ChatOllama(
        model=config['ollama']['llm_model'],
        temperature=0.3,
    )

    if not os.path.exists(config['paths']['persist_dir']):
        vector_store, chunks = build_knowledge_base(config)
    else:
        embeddings = OllamaEmbeddings(model=config['ollama']['embedding_model'])
        vector_store = Chroma(
            embedding_function=embeddings,
            persist_directory=config['paths']['persist_dir'],
            collection_name=config['retrieval']['collection_name'],
        )
        loader = DocumentLoader(config['paths']['data_dir'])
        chunks = loader.load_all()
        print(f"[加载] 加载已有知识库，共 {vector_store._collection.count()} 个向量")

    vector_retriever = vector_store.as_retriever(
        search_kwargs={"k": config['retrieval']['top_k']}
    )

    hybrid_retriever = HybridRetriever(
        vector_retriever=vector_retriever,
        top_k=config['retrieval']['top_k']
    )
    hybrid_retriever.build_bm25_index(chunks)

    reranker = Reranker(
        top_n=config['retrieval']['rerank_top_n']
    )

    memory = WindowMemory(
        window_size=config['memory']['window_size']
    )

    router = IntentRouter(
        llm=llm,
        threshold=config['router']['intent_threshold']
    )

    rag_chain = RAGChain(
        llm=llm,
        retriever=hybrid_retriever,
        reranker=reranker,
        memory=memory,
        router=router
    )

    print("\n" + "=" * 60)
    print("招聘知识库多轮问答智能体已启动")
    print("=" * 60)
    print("支持连续追问，系统会自动记住上下文")
    print("知识库外问题会自动拒答")
    print("输入 'quit' 退出，输入 'clear' 清空对话历史")
    print("=" * 60 + "\n")

    while True:
        question = input("请输入问题: ").strip()
        if question.lower() in ['quit', 'exit', 'q']:
            print("再见！")
            break
        if question.lower() == 'clear':
            memory.clear()
            print("对话历史已清空")
            continue
        if not question:
            continue

        try:
            memory.add_user_message(question)
            result = rag_chain.query(question)
            memory.add_ai_message(result['answer'])

            print(f"\n[回答] {result['answer']}")
            source = result.get('source', 'unknown')
            intent = result.get('intent', 'unknown')
            confidence = result.get('confidence', 0.0)
            print(f"[来源] {source} | [意图] {intent}")
            print(f"[置信度] {confidence:.2f}")
            print("-" * 60)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[错误] {e}")


if __name__ == "__main__":
    main()