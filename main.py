import math
from plistlib import loads

import requests
import json
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)
# 请确保环境变量中已经设置了 TAVILY_API_KEY，获取API官网地址：https://app.tavily.com/home
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
MODEL = "deepseek-chat"
client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

"""
# ==========================================
# 1. 本地真正的工具函数执行逻辑：调用 Tavily API
# ==========================================
def get_weather(query: str) -> str:

    print(f"\n🌍 [Tool 执行中] 正在通过 Tavily 搜索: {query} ...")

    url = "https://api.tavily.com/search"
    headers = {"Content-Type": "application/json"}
    payload = {
        "api_key": os.environ.get("TAVILY_API_KEY"),
        "query": query,
        "search_depth": "basic",  # 基础搜索速度更快
        "include_answer": True,  # 让 Tavily 尝试直接提取简短回答
        "max_results": 3  # 只要前 3 个最相关的网页结果
    }

    response = requests.post(url, json=payload, headers=headers)

    if response.status_code == 200:
        data = response.json()
        # 提取有价值的信息返回给大模型（优先返回 Tavily 的总结内容）
        result_text = data.get("answer", "")
        if not result_text:
            # 如果没有直接 answer，就把搜索到的 snippet 组装起来
            snippets = [result["content"] for result in data.get("results", [])]
            result_text = "\n".join(snippets)
        return json.dumps({"status": "success", "search_result": result_text}, ensure_ascii=False)
    else:
        return json.dumps({"status": "error", "message": f"Tavily API 请求失败: {response.text}"})

"""

def get_weather(query: str):
    print(f"🔧 [本地执行中] 正在查询 {query} 的天气...")

    # 这里可以是发HTTP请求、查数据库等真实操作
    if query == "北京":
        return '{"temp": 25, "condition": "晴"}'
    return '{"temp": 20, "condition": "未知"}'

def calculate(expression: str) -> str:
    """安全的数学计算工具，支持基本运算和常用数学函数"""
    # 安全白名单：只允许数学相关的函数和运算符
    allowed_names = {
        "abs": abs, "round": round, "min": min, "max": max,
        "pow": pow, "sum": sum,
        "sqrt": math.sqrt, "log": math.log, "log10": math.log10,
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "pi": math.pi, "e": math.e,
    }

    try:
        # 使用 eval 配合白名单，防止代码注入
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return json.dumps({
            "expression": expression,
            "result": result,
            "status": "success"
        }, ensure_ascii=False)
    except Exception as e:
        return json.dumps({
            "expression": expression,
            "error": str(e),
            "status": "failed"
        }, ensure_ascii=False)

weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "获取指定城市的当前天气信息，包括气温（摄氏度）、天气状况和湿度。"
                "当用户询问某个城市的天气、气温、是否需要带伞/穿外套等问题时，调用此工具。"
                "目前支持的城市：北京、上海、广州、深圳、杭州。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要查询天气的城市名称，例如：北京、上海、广州，对应的日期，例如：今天、明天、后天，以及需要查询的天气信息，例如：天气、气温、湿度等"
                    }
                },
                "required": ["query"]
            }
        }
    }
calculate_tool = {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "执行数学计算，支持加减乘除、幂运算、三角函数、对数等。"
                "当用户需要精确计算数学表达式时调用此工具。"
                "输入应为合法的 Python 数学表达式，例如：'2**10'、'sqrt(144)'、'7654321 * 1234567'。"
                "注意：不要用此工具回答不涉及计算的问题。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的数学表达式，使用 Python 语法，例如：'2**10'、'sqrt(144)'"
                    }
                },
                "required": ["expression"]
            }
        }
    }

tools = [weather_tool,calculate_tool,]

def call_llm_with_tools(messages: list, tools: list) -> dict:
    """向 LLM 发送带工具定义的请求，返回完整的响应对象"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto",  # "auto" 让 LLM 自主决定是否调用工具
        temperature=0.7,
        max_tokens=2048
    )
    return response


# 建立工具名称到函数的映射（工具注册表），方便根据 LLM 返回的名称动态调用
TOOL_REGISTRY = {
    "get_weather": get_weather,
    "calculate": calculate,
}

def execute_tool_calls(assistant_message) -> list:
    """
    解析并执行 LLM 消息中的所有工具调用请求。

    参数:
        assistant_message: LLM 生成的消息对象，包含 tool_calls 列表。

    返回:
        list: 包含工具执行结果的消息列表，格式符合 OpenAI API 的 tool 角色要求。
    """
    tool_results = []

    # 如果 LLM 没有发起工具调用，直接返回空结果列表
    if not assistant_message.tool_calls:
        return tool_results

    # 遍历 LLM 请求的所有工具调用（LLM 可能会一次性请求调用多个工具）
    for tool_call in assistant_message.tool_calls:

        # 提取工具名称和 LLM 生成的参数（参数通常为 JSON 字符串，需解析为字典）
        func_name = tool_call.function.name
        func_args = json.loads(tool_call.function.arguments)

        print(f"🔧 正在执行工具：{func_name}，参数：{func_args}")

        # 在注册表中查找对应的函数并传入参数执行
        if func_name in TOOL_REGISTRY:
            # 使用 ** 语法将字典解包为函数的关键字参数
            result = TOOL_REGISTRY[func_name](**func_args)
        else:
            # 如果 LLM 请求了一个未定义的工具，返回错误信息给模型
            result = json.dumps({"error": f"未知工具：{func_name}"})

        print(f"📋 执行结果：{result}")

        # 将执行结果封装为特定的消息格式
        # 核心要点：role 必须为 "tool"，且 tool_call_id 必须与原始请求的 id 严格一致
        tool_results.append({
            "role": "tool",
            "tool_call_id": tool_call.id,  # 关键：用于 LLM 匹配请求与响应
            "content": str(result)  # 结果内容需转为字符串
        })

    return tool_results

def function_calling_pipeline(
    user_message: str,
    tools: list,
    tool_registry: dict,
    system_prompt: str = "你是一个有用的助手。",
    model: str = "deepseek-chat",
    verbose: bool = True
) -> str:
    """
    完整的 Function Calling 管线（单轮工具调用）

    参数：
        user_message: 用户输入
        tools: 工具定义列表（JSON Schema）
        tool_registry: 工具名称到函数的映射字典
        system_prompt: 系统提示词
        model: 模型名称
        verbose: 是否打印中间过程

    返回：
        LLM 的最终回答文本
    """
    # 步骤 1：构建消息历史
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]

    # 步骤 2-3：发送请求，获取 LLM 决策
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=0.7,
        max_tokens=2048
    )
    assistant_message = response.choices[0].message

    # 如果 LLM 不需要调用工具，直接返回回答
    if not assistant_message.tool_calls:
        if verbose:
            print("💬 LLM 直接回答（未调用工具）")
        return assistant_message.content

    # 步骤 4：执行工具调用
    if verbose:
        print(f"🔧 LLM 决定调用 {len(assistant_message.tool_calls)} 个工具")

    messages.append(assistant_message.model_dump())

    for tool_call in assistant_message.tool_calls:
        func_name = tool_call.function.name
        func_args = json.loads(tool_call.function.arguments)

        if verbose:
            print(f"  → {func_name}({func_args})")

        # 执行工具
        if func_name in tool_registry:
            result = tool_registry[func_name](**func_args)
        else:
            result = json.dumps({"error": f"未知工具：{func_name}"})

        if verbose:
            print(f"  ← {result[:200]}")  # 截断过长的输出

        # 步骤 5：将结果追加到消息历史
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result
        })

    # 步骤 6：再次调用 LLM 生成最终回答
    final_response = client.chat.completions.create(
        model=model, messages=messages,
        tools=tools, temperature=0.7, max_tokens=2048
    )

    final_answer = final_response.choices[0].message.content
    if verbose:
        print(f"✅ 最终回答生成完成")

    return final_answer

if __name__ == '__main__':
    print("天气查询测试：", get_weather("搜索北京今天的天气"))
    print("计算测试：", calculate("7654321 * 1234567"))
    print(f"✅ 已注册 {len(tools)} 个工具：{[t['function']['name'] for t in tools]}")

    # 测试：一个需要工具的问题
    messages = [
        {"role": "system", "content": "你是一个有用的助手，可以查询天气和进行数学计算。"},
        {"role": "user", "content": "北京今天天气怎么样？"}
    ]

    response = call_llm_with_tools(messages, tools)
    assistant_message = response.choices[0].message

    # 检查 LLM 是否决定调用工具
    print(f"LLM 是否调用工具：{assistant_message.tool_calls is not None}")
    if assistant_message.tool_calls:
        for tool_call in assistant_message.tool_calls:
            print(f"  工具名称：{tool_call.function.name}")
            print(f"  调用参数：{tool_call.function.arguments}")
            print(f"  调用 ID：{tool_call.id}")
    else:
        print(f"  直接回答：{assistant_message.content}")

    # 调用执行函数，处理 assistant_message 中的工具请求
    tool_results = execute_tool_calls(assistant_message)
    print(f"\n✅ 工具执行完毕，共完成 {len(tool_results)} 个任务")

    # 测试 1：需要天气工具的问题
    print("=" * 60)
    print("测试 1：天气查询")
    print("=" * 60)

    answer = function_calling_pipeline(
        "上海今天天气怎么样？需要带伞吗？",
        tools=tools,
        tool_registry=TOOL_REGISTRY
    )
    print(f"\n🤖 {answer}\n")

    # 测试 2：需要计算工具的问题
    print("=" * 60)
    print("测试 2：数学计算")
    print("=" * 60)
    answer = function_calling_pipeline(
        "请帮我计算 2 的 20 次方是多少？",
        tools=tools,
        tool_registry=TOOL_REGISTRY
    )
    print(f"\n🤖 {answer}\n")

    # 测试 3：不需要工具的问题
    print("=" * 60)
    print("测试 3：纯知识问答（不需要工具）")
    print("=" * 60)
    answer = function_calling_pipeline(
        "请简要解释什么是 Function Calling？",
        tools=tools,
        tool_registry=TOOL_REGISTRY
    )
    print(f"\n🤖 {answer}\n")

    # 测试 4：需要同时调用两个工具的问题
    print("=" * 60)
    print("测试 4：多工具调用")
    print("=" * 60)
    answer = function_calling_pipeline(
        "北京今天多少度？另外帮我算一下 sqrt(144) + 3.14 * 2",
        tools=tools,
        tool_registry=TOOL_REGISTRY
    )
    print(f"\n🤖 {answer}")


