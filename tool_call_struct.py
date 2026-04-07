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


# 获取带工具调用的响应
response = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
    tools=tools,
    tool_choice="auto"
)

assistant_message = response.choices[0].message

# 检查是否包含工具调用
if assistant_message.tool_calls:
    for tool_call in assistant_message.tool_calls:
        print(f"调用 ID：{tool_call.id}")                    # 唯一标识符
        print(f"工具类型：{tool_call.type}")                 # 通常是 "function"
        print(f"函数名称：{tool_call.function.name}")        # 要调用的函数名
        print(f"函数参数：{tool_call.function.arguments}")   # JSON 格式的参数
        print("-" * 40)