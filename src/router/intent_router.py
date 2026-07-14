import json
import re
from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate


class IntentRouter:
    def __init__(self, llm: ChatOllama, threshold: float = 0.5):
        self.llm = llm
        self.threshold = threshold

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个意图识别分类器。请根据用户问题，从以下类别中选择最匹配的一个，并仅输出JSON格式，不要有其他内容。

类别列表：
- position: 岗位职责、任职要求、晋升、工作内容
- salary: 薪资、绩效、奖金、调薪
- benefits: 福利、年假、育儿假、病假、婚假、产假、五险一金、补贴、体检、团建、培训
- interview: 面试流程、面试轮次、面试内容、Offer
- attendance: 考勤、打卡、迟到、早退、请假、出差
- onboarding: 入职流程、入职手续、合同、投递、简历、招聘渠道、网申
- out_of_kb: 不属于以上任何类别

输出格式示例：{"intent": "benefits", "confidence": 0.95, "reasoning": "涉及年假福利"}"""),
            ("human", "用户问题: {question}")
        ])

    def route(self, question: str) -> dict:
        default = {
            'can_answer': False,
            'intent': 'out_of_kb',
            'confidence': 0.0,
            'reasoning': '无法识别意图或解析失败'
        }

        # 第一步：规则兜底（关键词匹配）
        intent_by_keyword = self._rule_based_match(question)
        if intent_by_keyword:
            print(f"[规则匹配] 匹配到: {intent_by_keyword}")
            return {
                'can_answer': True,
                'intent': intent_by_keyword,
                'confidence': 0.85,
                'reasoning': f'关键词匹配到 {intent_by_keyword}'
            }

        # 第二步：模型识别
        try:
            messages = self.prompt.format_messages(question=question)
            response = self.llm.invoke(messages)
            content = response.content.strip()
            print(f"[路由原始响应] {content}")

            json_match = re.search(r'\{[^{}]*\}', content)
            if json_match:
                json_str = json_match.group()
                result = json.loads(json_str)
                intent = result.get('intent', 'out_of_kb')
                confidence = result.get('confidence', 0.0)
                can_answer = intent != 'out_of_kb' and confidence >= self.threshold
                return {
                    'can_answer': can_answer,
                    'intent': intent,
                    'confidence': confidence,
                    'reasoning': result.get('reasoning', '')
                }
            else:
                print("[警告] 未找到JSON，从文本中尝试抽取类别")
                for cat in ['position', 'salary', 'benefits', 'interview', 'attendance', 'onboarding']:
                    if cat in content.lower():
                        return {
                            'can_answer': True,
                            'intent': cat,
                            'confidence': 0.6,
                            'reasoning': f'从文本中抽取到 {cat}'
                        }
        except Exception as e:
            print(f"[路由解析异常] {e}")

        return default

    def _rule_based_match(self, question: str) -> str:
        """基于关键词的快速匹配（兜底）"""
        keywords = {
            'position': ['岗位职责', '任职要求', '晋升', '工作内容', '职责', '要求', '岗位', '做什么'],
            'salary': ['薪资', '工资', '薪酬', '绩效', '奖金', '调薪', '收入', '月薪', '年薪'],
            'benefits': ['福利', '年假', '育儿假', '病假', '婚假', '产假', '五险一金', '公积金', '补贴', '体检', '团建', '培训', '假期', '休假'],
            'interview': ['面试', '面经', '几轮', '面试内容', 'Offer', '录用', '面试流程'],
            'attendance': ['考勤', '打卡', '迟到', '早退', '请假', '出差', '加班', '上班时间', '下班时间', '工作时间', '工时', '作息'],
            'onboarding': ['入职', '入职流程', '入职手续', '合同', '转正', '投递', '简历', '招聘渠道', '网申', '怎么投', '在哪投']
        }
        for cat, words in keywords.items():
            for w in words:
                if w in question:
                    return cat
        return None