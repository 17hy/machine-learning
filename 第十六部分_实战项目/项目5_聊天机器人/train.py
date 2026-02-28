"""
项目5：聊天机器人系统
基于GPT的多轮对话
"""
import openai
import argparse
from pathlib import Path
import json
from datetime import datetime


class ChatBot:
    """聊天机器人"""
    
    def __init__(self, api_key, system_prompt="你是一个有帮助的助手。"):
        openai.api_key = api_key
        self.system_prompt = system_prompt
        self.conversation_history = []
        self.max_history = 10
    
    def add_message(self, role, content):
        """添加消息到对话历史"""
        self.conversation_history.append({
            "role": role,
            "content": content
        })
        
        # 保持对话历史大小
        if len(self.conversation_history) > self.max_history:
            self.conversation_history.pop(0)
    
    def get_response(self, user_message):
        """获取AI响应"""
        self.add_message("user", user_message)
        
        messages = [
            {"role": "system", "content": self.system_prompt}
        ] + self.conversation_history
        
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=messages,
            temperature=0.7,
            max_tokens=500
        )
        
        assistant_message = response.choices[0].message.content
        self.add_message("assistant", assistant_message)
        
        return assistant_message
    
    def clear_history(self):
        """清空对话历史"""
        self.conversation_history = []
    
    def save_conversation(self, filepath):
        """保存对话记录"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump({
                'timestamp': datetime.now().isoformat(),
                'conversations': self.conversation_history
            }, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description='聊天机器人')
    parser.add_argument('--api-key', type=str, required=True, help='OpenAI API Key')
    parser.add_argument('--system-prompt', type=str, default='你是一个有帮助的助手。')
    parser.add_argument('--mode', type=str, default='cli', choices=['cli', 'server'])
    
    args = parser.parse_args()
    
    bot = ChatBot(args.api_key, args.system_prompt)
    
    if args.mode == 'cli':
        print("开始对话（输入'exit'退出）")
        while True:
            user_input = input("你: ")
            if user_input.lower() == 'exit':
                break
            
            response = bot.get_response(user_input)
            print(f"机器人: {response}\n")


if __name__ == '__main__':
    main()
