import os
from openai import OpenAI


class Small_Agent:
    def __init__(self, db_path="Red_memory3.db"):
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY", "your-api-key-here"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
        self.db_path = db_path
        self.chat_model = os.getenv("LLM_CHAT_MODEL", "gpt-3.5-turbo-1106")

    def small_chat(self, user_input):
        system_prompt = "你是一个信息总结处理的LLM助手。需要你把用户提问的信息总结成一句不超过10个字的主题"
        response = self.client.chat.completions.create(
            model=self.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input},
            ],
            temperature=0.7,
        )
        return response.choices[0].message.content