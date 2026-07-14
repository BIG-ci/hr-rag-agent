from typing import List
from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import BaseMessage


class WindowMemory:
    def __init__(self, window_size: int = 5):
        self.memory = ConversationBufferWindowMemory(
            k=window_size,
            return_messages=True,
            memory_key="chat_history"
        )
        self.history = []

    def add_user_message(self, content: str):
        self.history.append({"role": "user", "content": content})
        self.memory.chat_memory.add_user_message(content)

    def add_ai_message(self, content: str):
        self.history.append({"role": "assistant", "content": content})
        self.memory.chat_memory.add_ai_message(content)

    def get_messages(self) -> List[BaseMessage]:
        return self.memory.chat_memory.messages

    def get_history(self) -> List[dict]:
        return self.history

    def clear(self):
        self.memory.clear()
        self.history = []