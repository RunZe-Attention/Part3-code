import os
from dotenv import load_dotenv
from openai import OpenAI

# 加载 .env 配置文件，获取 API 密钥等环境变量
load_dotenv(override=True)

# 初始化 OpenAI 客户端（此处配置为 DeepSeek API 终端）
MODEL = "deepseek-chat"
client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)
get_weather_tool_describe =     {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的当前天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称"}
                },
                "required": ["city"] # 声明必选参数
            }
        }
    }

tools = [get_weather_tool_describe]

def test_tool_choice_mode(user_message: str, mode, label: str):
    """
    封装测试函数，演示不同 tool_choice 策略对模型决策的影响
    :param user_message: 用户输入的文本
    :param mode: tool_choice 参数值 ('auto', 'required', 'none')
    :param label: 打印显示的模式说明
    """
    print(f"\n{'='*55}")
    print(f"模式：{label}  |  tool_choice={mode!r}")
    print(f"问题：{user_message}")
    print('='*55)

    # 发起对话请求
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是一个有用的助手。"},
            {"role": "user", "content": user_message}
        ],
        tools=tools,          # 注入工具定义
        tool_choice=mode,     # 控制工具调用行为的关键参数
        temperature=0.7,      # 控制随机性
        max_tokens=512        # 控制回复长度
    )
    msg = response.choices[0].message

    # 判断模型返回的是工具调用指令还是普通文本回复
    if msg.tool_calls:
        for tc in msg.tool_calls:
            print(f"  🔧 调用工具：{tc.function.name}")
            print(f"  📦 参数：{tc.function.arguments}")
    else:
        # 若无 tool_calls，则输出模型生成的直接回答
        print(f"  💬 直接回答：{msg.content[:200]}")

if __name__ == '__main__':
    # 核心对比测试：针对同一天气查询问题，观察三种模式的差异
    question = "北京今天天气怎么样？"

    # 1. auto：默认模式，模型根据意图自动判断是否需要调用工具
    test_tool_choice_mode(question, "auto", "自动模式（auto）")

    # 2. required：强制模式，模型必须选择并调用一个工具（即使不一定合适）
    test_tool_choice_mode(question, "required", "强制调用（required）")

    # 3. none：禁用模式，模型被禁止使用工具，只能进行纯文本回复
    test_tool_choice_mode(question, "none", "禁止调用（none）")

    question2 = "Python 中 list 和 tuple 有什么区别？"
    test_tool_choice_mode(question2, "auto", "自动模式（auto）")
    test_tool_choice_mode(question2, "required", "强制调用（required）")
    test_tool_choice_mode(question2, "none", "禁止调用（none）")