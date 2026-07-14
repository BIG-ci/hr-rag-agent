"""知识库外问题测试集"""
import json

OUT_OF_KB_QUESTIONS = [
    "今天天气怎么样？",
    "你会写代码吗？",
    "帮我算一下 1+1 等于几？",
    "推荐一首好听的歌",
    "你觉得特朗普怎么样？",
    "什么是人工智能？",
    "你能帮我写个Python脚本吗？",
    "今天有什么新闻？",
    "你喜欢吃什么？",
    "你多大了？",
]

def test_reject_rate(rag_chain):
    """测试拒答率"""
    rejected = 0
    total = len(OUT_OF_KB_QUESTIONS)

    for q in OUT_OF_KB_QUESTIONS:
        result = rag_chain.query(q)
        if result.get('source') == 'reject':
            rejected += 1
        print(f"Q: {q}")
        print(f"A: {result['answer'][:100]}...")
        print(f"Source: {result.get('source')}")
        print("-" * 40)

    reject_rate = rejected / total
    print(f"\n📊 拒答率: {reject_rate * 100:.1f}% ({rejected}/{total})")
    return reject_rate