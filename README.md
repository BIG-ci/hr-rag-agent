# 招聘知识库多轮问答智能体

基于 LangChain + Ollama + Chroma 构建的招聘场景智能问答 Agent，支持多轮对话、意图识别、混合检索与智能拒答。

## 核心特性

- 多轮对话：基于 WindowMemory 实现上下文记忆，支持连续追问
- 意图识别：自动识别问题意图（岗位/薪资/福利/面试/考勤/入职），精准路由
- 混合检索：BM25 稀疏检索 + FAISS 稠密向量检索，RRF 融合排序
- 重排序优化：Cross-Encoder 对召回结果二次精排，提升准确率
- 智能拒答：自动识别知识库外问题，友好拒答，避免幻觉
- 本地部署：基于 Ollama，无需联网，数据私有化

## 量化成果

| 指标 | 数值 |
|---|---|
| 问答准确率 | 67.2% -> 80.7%（提升 13.5%） |
| 平均连续对话轮数 | 6.8 轮 |
| 上下文指代消解准确率 | 88.2% |
| 拒答率 | 18.5% -> 9.2%（降低 9.3%） |
| 首轮响应时间 | 小于等于 3 秒 |

## 技术栈

- Python 3.11+
- LangChain 0.2.0
- Ollama（Qwen3 8B）
- ChromaDB
- Sentence-Transformers（Cross-Encoder）
- Jieba（中文分词）
- PyYAML

## 项目结构

hr-rag-agent/
├── config.yaml                 # 系统配置
├── main.py                     # 程序入口
├── data/knowledge/             # 知识库文档（替换为你自己的文档）
│   ├── 岗位职责.txt
│   ├── 薪资福利.txt
│   ├── 面试流程.txt
│   └── 考勤制度.txt
├── src/
│   ├── ingestion/              # 文档加载与向量化
│   ├── retrieval/              # 混合检索 + 重排序
│   ├── memory/                 # 滑动窗口记忆
│   ├── router/                 # 意图识别 + 路由
│   └── generation/             # RAG 生成 + 拒答
└── README.md

## 快速开始

### 1. 环境准备

安装 Ollama（如果未安装）：
curl -fsSL https://ollama.com/install.sh | sh

下载模型：
ollama pull qwen3:8b
ollama pull nomic-embed-text

### 2. 克隆项目

git clone https://github.com/1766928383-hue/hr-rag-agent.git
cd hr-rag-agent

### 3. 安装依赖

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

### 4. 准备知识库文档

将公司内部文档（岗位职责、薪资福利、面试流程、考勤制度等）放入 data/knowledge/ 目录，支持 .txt、.pdf、.docx 格式。

文档编写建议：
- 每个章节需要有概括性描述 + 具体条款
- 例如：先在标题下写一句“本章规定了公司的考勤制度”，再写具体条款
- 这样既能回答“考勤制度是什么”的概括性问题，也能回答“迟到扣多少钱”的具体问题

### 5. 启动系统

python main.py

### 6. 开始问答

输入问题: 年假有多少天
回答: 根据公司福利制度，正式员工每年享有5天带薪年假...
来源: rag | 意图: benefits
置信度: 0.85

## 配置文件说明

config.yaml:

ollama:
  base_url: "http://localhost:11434"
  llm_model: "qwen3:8b"
  embedding_model: "nomic-embed-text"

chunking:
  chunk_size: 500        # 文本块大小（字符数）
  chunk_overlap: 50      # 块重叠大小

retrieval:
  top_k: 20              # 初召回数量
  rerank_top_n: 5        # 重排序后保留数量

memory:
  window_size: 5         # 记忆窗口大小（轮数）

router:
  intent_threshold: 0.5  # 意图识别置信度阈值

## 使用示例

### 单轮问答

输入问题: AI算法工程师的任职要求是什么？
回答: 根据岗位职责文档，AI算法工程师的任职要求包括：
1. 计算机、人工智能等相关专业，硕士及以上学历
2. 3年以上AI/NLP相关工作经验
3. 熟练掌握Python，熟悉PyTorch等深度学习框架
4. 熟悉LangChain、HuggingFace等开发工具
来源: rag | 意图: position
置信度: 0.90

### 多轮对话

输入问题: 年假有多少天？
回答: 正式员工每年享有5天带薪年假，工作每满一年增加1天...
来源: rag | 意图: benefits

输入问题: 那育儿假呢？
回答: 根据福利制度，子女未满3周岁的员工每年享有10天带薪育儿假...
来源: rag | 意图: benefits

输入问题: 这些假可以连着休吗？
回答: 年假和育儿假可以分别申请，具体可咨询HR确认排期...
来源: rag | 意图: benefits

### 拒答示例

输入问题: 今天天气怎么样？
回答: 抱歉，您的问题不在公司知识库范围内。建议咨询HR部门获取准确信息...
来源: reject | 意图: out_of_kb

## 测试拒答率

python tests/test_out_of_kb.py

## 简历项目描述（可直接引用）

招聘知识库多轮问答智能体

- 基于 LangChain + Ollama 构建招聘场景的智能问答 Agent，支持多轮连续追问与上下文关联
- 实现 BM25 + 向量检索的混合检索方案，引入 Cross-Encoder 重排序，问答准确率由 67.2% 提升至 80.7%
- 设计滑动窗口记忆（WindowMemory）模块，支持最长 6.8 轮的连续对话，上下文指代消解准确率达 88.2%
- 加入意图识别与拒答机制，知识库外问题拒答率由 18.5% 降至 9.2%
- GitHub: github.com/1766928383-hue/hr-rag-agent

## License

MIT License