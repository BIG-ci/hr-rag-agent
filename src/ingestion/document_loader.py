import os
from typing import List
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
from langchain.schema import Document


class DocumentLoader:
    SUPPORTED_EXTENSIONS = {
        '.txt': TextLoader,
        '.pdf': PyPDFLoader,
        '.docx': Docx2txtLoader,
    }

    def __init__(self, data_dir: str):
        self.data_dir = data_dir

    def load_all(self) -> List[Document]:
        all_docs = []
        for file in os.listdir(self.data_dir):
            file_path = os.path.join(self.data_dir, file)
            ext = os.path.splitext(file)[1].lower()
            if ext not in self.SUPPORTED_EXTENSIONS:
                continue

            try:
                if ext == '.txt':
                    docs = self._load_txt(file_path)
                else:
                    loader = self.SUPPORTED_EXTENSIONS[ext](file_path)
                    docs = loader.load()
                for doc in docs:
                    doc.metadata['source'] = file
                    doc.metadata['category'] = self._classify_category(file)
                all_docs.extend(docs)
                print(f"已加载: {file} ({len(docs)} 个片段)")
            except Exception as e:
                print(f"加载失败: {file} - {e}")
        return all_docs

    def _load_txt(self, file_path: str) -> List[Document]:
        encodings = ['utf-8', 'gbk', 'gb2312', 'ansi']
        for enc in encodings:
            try:
                loader = TextLoader(file_path, encoding=enc)
                return loader.load()
            except UnicodeDecodeError:
                continue
        # fallback
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        return [Document(page_content=content, metadata={})]

    def _classify_category(self, filename: str) -> str:
        keywords = {
            '岗位': 'position',
            '薪资': 'salary',
            '福利': 'benefits',
            '面试': 'interview',
            '考勤': 'attendance',
        }
        for key, cat in keywords.items():
            if key in filename:
                return cat
        return 'general'