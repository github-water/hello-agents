# ============================================================================
# 第一个智能体：基于 ReAct 范式的旅行助手
# ============================================================================
#
# 【整体设计思路】
# 本文件实现了一个最简的 ReAct（Reasoning + Acting）智能体，核心架构为：
#
#   LLM（大脑） + 工具（手脚） + 循环（行动机制）
#
# ReAct 循环流程：
#   用户输入 → [思考 Thought → 行动 Action → 观察 Observation] × N → Finish[最终答案]
#
# 设计要点：
#   1. System Prompt 约束 LLM 输出为结构化 JSON，替代不可靠的文本+正则解析
#   2. 工具函数通过字典注册，主循环按名称动态查找并调用，扩展新工具只需加一行
#   3. LLM 客户端封装为类，屏蔽不同 API 服务的差异，更换模型只需改 .env 配置
#   4. 最大循环次数限制（5次）防止 Agent 无限循环消耗资源
#   5. 所有配置从 .env 文件读取，避免密钥硬编码泄露
#
# 模块划分：
#   - 第①层：System Prompt（定义 Agent 角色与输出格式约束）
#   - 第②层：工具函数（Agent 与外部世界交互的接口）
#   - 第③层：LLM 客户端（Agent 的"大脑"，负责推理与决策）
#   - 第④层：主循环（ReAct 循环引擎，串联思考、行动、观察）
# ============================================================================


# ---- 第①层：System Prompt ------------------------------------------------
# 【设计思路】Prompt 是 Agent 行为的"宪法"，决定了 LLM 如何思考和输出。
# 关键决策：采用 JSON 格式而非自由文本，因为：
#   - json.loads() 解析远比正则匹配可靠
#   - JSON 天然支持多种参数类型（字符串/数字/布尔），不受正则局限
#   - 结构化输出是现代 Agent 开发的最佳实践（OpenAI Function Calling 也采用此思路）
AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户的请求，并使用可用工具一步步地解决问题。

# 可用工具:
- `get_weather(city: str)`: 查询指定城市的实时天气。
- `get_attraction(city: str, weather: str)`: 根据城市和天气搜索推荐的旅游景点。

# 输出格式要求:
你的每次回复必须严格遵循以下JSON格式，不要输出任何其他内容：
{
  "thought": "你的思考过程和下一步计划",
  "action": {
    "name": "工具名称或Finish",
    "args": {"参数名": "参数值"}
  }
}

当需要调用工具时，action.name 为工具名称，action.args 为工具参数字典。
当收集到足够信息可以回答用户问题时，action.name 为 "Finish"，action.args 为 {"answer": "最终答案"}。

# 重要提示:
- 每次只输出一个JSON对象
- 不要在JSON前后添加任何额外文字或markdown标记
- 确保输出合法的JSON格式

请开始吧！
"""


# ---- 基础设施：环境配置 ----------------------------------------------------
# 【设计思路】将敏感配置（API密钥、模型地址）从代码中剥离到 .env 文件，
# 遵循"配置与代码分离"原则，便于部署切换且防止密钥泄露。
from dotenv import load_dotenv
load_dotenv()
import requests

# ---- 第②层：工具函数 ------------------------------------------------------
# 【设计思路】工具是 Agent 与外部世界交互的唯一通道。
# 每个工具函数遵循统一契约：接收结构化参数 → 返回字符串描述。
# 返回字符串而非复杂对象，是因为 LLM 只能理解自然语言，工具输出需要能被
# LLM 直接"阅读"并继续推理。这就是 Observation 传入 prompt_history 的原因。

def get_weather(city: str) -> str:
    """
    ���过调用 wttr.in API 查询真实的天气信息。
    """
    # API端点，我们请求JSON格式的数据
    url = f"https://wttr.in/{city}?format=j1"
    
    try:
        # 发起网络请求
        response = requests.get(url)
        # 检查响应状态码是否为200 (成功)
        response.raise_for_status() 
        # 解析返回的JSON数据
        data = response.json()
        
        # 提取当前天气状况
        current_condition = data['current_condition'][0]
        weather_desc = current_condition['weatherDesc'][0]['value']
        temp_c = current_condition['temp_C']
        
        # 【关键】格式化成自然语言返回，而非返回原始JSON
        # LLM 需要理解观察结果才能继续推理，自然语言是最有效的载体
        return f"{city}当前天气：{weather_desc}，气温{temp_c}摄氏度"
        
    except requests.exceptions.RequestException as e:
        # 工具内部的错误也以自然语言返回，让 LLM 能理解失败原因并调整策略
        return f"错误：查询天气时遇到网络问题 - {e}"
    except (KeyError, IndexError) as e:
        return f"错误：解析天气数据失败，可能是城市名称无效 - {e}"



import os
from tavily import TavilyClient

def get_attraction(city: str, weather: str) -> str:
    """
    根据城市和天气，使用Tavily Search API搜索并返回优化后的景点推荐。
    """
    # 从环境变量获取API密钥（已通过 load_dotenv 加载 .env）
    api_key = os.environ.get("TAVILY_API_KEY")

    if not api_key:
        return "错误：未配置TAVILY_API_KEY。"

    # 初始化Tavily客户端
    tavily = TavilyClient(api_key=api_key)
    
    # 构造查询：将城市和天气信息组合，让搜索引擎返回更精准的结果
    # 【设计思路】工具内部的查询构造也是一种"小推理"，利用已知信息（天气）
    # 来优化搜索效果，体现了 Agent 的信息链式传递能力
    query = f"'{city}' 在'{weather}'天气下最值得去的旅游景点推荐及理由"
    
    try:
        response = tavily.search(query=query, search_depth="basic", include_answer=True)
        
        # Tavily 的 include_answer=True 会返回综合摘要，优先使用
        if response.get("answer"):
            return response["answer"]
        
        # 降级策略：没有摘要时格式化原始搜索结果
        formatted_results = []
        for result in response.get("results", []):
            formatted_results.append(f"- {result['title']}: {result['content']}")
        
        if not formatted_results:
             return "抱歉，没有找到相关的旅游景点推荐。"

        return "根据搜索，为您找到以下信息：\n" + "\n".join(formatted_results)

    except Exception as e:
        return f"错误：执行Tavily搜索时出现问题 - {e}"


# ---- 工具注册表 ------------------------------------------------------------
# 【设计思路】采用字典注册模式而非 if/elif 分支，这是 Agent 框架的常见设计。
# 优势：
#   1. 扩展新工具只需加一行：`"new_tool": new_tool_func`
#   2. 主循环通过 `available_tools[action_name]` 动态查找，代码零改动
#   3. 可在运行时动态检查工具是否存在，优雅处理 LLM 幻觉出的不存在工具
available_tools = {
    "get_weather": get_weather,
    "get_attraction": get_attraction,
}

# ---- 第③层：LLM 客户端 ----------------------------------------------------
# 【设计思路】将 LLM 调用封装为类而非裸函数，因为：
#   1. 初始化时绑定 model/api_key/base_url，避免每次调用都传这些参数
#   2. 屏蔽不同 OpenAI 兼容服务的差异（DeepSeek/Qwen/硅基流动等），更换模型只需改 .env
#   3. 未来可在此类中扩展流式输出、重试、token 计数等能力，不影响主循环
from openai import OpenAI

class OpenAICompatibleClient:
    """
    一个用于调用任何兼容OpenAI接口的LLM服务的客户端。
    """
    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(self, prompt: str, system_prompt: str) -> str:
        """调用LLM API来生成回应。"""
        print("正在调用大语言模型...")
        try:
            # 【设计思路】每次调用都传入完整 system_prompt，
            # 确保 LLM 在每一轮循环中都遵守输出格式约束
            messages = [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': prompt}
            ]
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=False
            )
            answer = response.choices[0].message.content
            print("大语言模型响应成功。")
            return answer
        except Exception as e:
            print(f"调用LLM API时发生错误: {e}")
            return "错误：调用语言模型服务时出错。"

import json
import re

# ---- 配置加载 --------------------------------------------------------------
# 【设计思路】所有敏感配置从 .env 读取，代码中不出现任何硬编码密钥。
# .env 文件应加入 .gitignore，防止密钥被提交到版本库。
# 从 .env 文件读取配置信息
API_KEY = os.environ.get("LLM_API_KEY")
BASE_URL = os.environ.get("LLM_BASE_URL")
MODEL_ID = os.environ.get("LLM_MODEL_ID")

llm = OpenAICompatibleClient(
    model=MODEL_ID,
    api_key=API_KEY,
    base_url=BASE_URL
)

# ---- 第④层：ReAct 主循环 --------------------------------------------------
# 【设计思路】这是整个 Agent 的"引擎"，实现 ReAct 范式的核心循环：
#
#   Thought → Action → Observation → Thought → Action → ... → Finish
#
# 关键设计决策：
#   1. prompt_history 用列表累积所有对话历史，LLM 每轮都能看到完整上下文
#   2. 最大循环 5 次防止无限循环（Agent 可能陷入重复调用同一工具的死循环）
#   3. JSON 解析失败时将错误作为 Observation 反馈给 LLM，让它自我纠正格式
#   4. 工具不存在时也作为 Observation 反馈，而非直接报错终止
# 这体现了 Agent 的"容错自愈"思想：错误信息本身也是一种有用的观察

# --- 2. 初始化 ---
user_prompt = "你好，请帮我查询一下今天北京的天气，然后根据天气推荐一个合适的旅游景点。"
prompt_history = [f"用户请求: {user_prompt}"]

print(f"用户输入: {user_prompt}\n" + "="*40)

# --- 3. 运行主循环 ---
for i in range(5): # 设置最大循环次数，防止无限循环
    
    print(f"--- 循环 {i+1} ---\n")
    
    # 3.1. 构建 Prompt
    # 【设计思路】将所有历史拼接为单一字符串作为 user message。
    # LLM 能从历史中看到完整的 Thought-Action-Observation 链，
    # 从而理解"我之前做了什么、得到了什么结果、下一步该做什么"。
    # 这就是 ReAct 范式的核心：上下文即记忆。
    full_prompt = "\n".join(prompt_history)
    
    # 3.2. 调用LLM进行思考
    llm_output = llm.generate(full_prompt, system_prompt=AGENT_SYSTEM_PROMPT)
    print(f"模型输出:\n{llm_output}\n")

    # 3.3. 解析JSON输出
    # 【设计思路】LLM 可能不严格遵守"只输出JSON"的约束，
    # 常见违规行为是将 JSON 包在 ```json ... ``` markdown 代码块中。
    # 这段预处理逻辑兼容了这种情况，提高了 Agent 的鲁棒性。
    json_str = llm_output.strip()
    if json_str.startswith("```"):
        json_str = re.sub(r'^```(?:json)?\s*\n?', '', json_str)
        json_str = re.sub(r'\n?```\s*$', '', json_str)
        json_str = json_str.strip()

    try:
        parsed = json.loads(json_str)
        thought = parsed.get("thought", "")
        action = parsed.get("action", {})
        action_name = action.get("name", "")
        action_args = action.get("args", {})
    except json.JSONDecodeError:
        # 【设计思路】解析失败不是终点，而是新一轮观察的起点。
        # 将错误信息反馈给 LLM，让它看到"上一次输出格式有问题"，
        # LLM 通常会在下一轮自动修正格式——这就是 Agent 的自愈能力。
        observation = f"错误: 无法解析JSON输出。请确保你的回复是合法的JSON格式。原始输出: {llm_output}"
        observation_str = f"Observation: {observation}"
        print(f"{observation_str}\n" + "="*40)
        prompt_history.append(llm_output)
        prompt_history.append(observation_str)
        continue

    # 将本轮思考与行动记录到历史，供下一轮 LLM 参考
    prompt_history.append(f"Thought: {thought}\nAction: {action_name}({action_args})")

    # 3.4. 执行行动
    # 【设计思路】根据 action_name 分为两条路径：
    #   - "Finish" → Agent 认为已收集足够信息，输出最终答案，循环终止
    #   - 其他 → 调用对应工具，获取 Observation，继续循环
    if action_name == "Finish":
        final_answer = action_args.get("answer", "")
        print(f"任务完成，最终答案: {final_answer}")
        break

    # 【设计思路】动态调用：通过字典查找 + 字典解包实现。
    # `available_tools[action_name]` 取出函数对象，
    # `**action_args` 将 JSON 参数字典展开为 Python 关键字参数。
    # 例如：action_args={"city": "北京"} → get_weather(city="北京")
    if action_name in available_tools:
        observation = available_tools[action_name](**action_args)
    else:
        # LLM 幻觉出不存在的工具名也是常见问题，优雅处理而非崩溃
        observation = f"错误：未定义的工具 '{action_name}'"

    # 3.5. 记录观察结果
    # 【设计思路】Observation 是 ReAct 循环的关键纽带。
    # 工具返回的结果通过 Observation 传入历史，LLM 在下一轮能看到：
    # "我调用了 get_weather，得到了北京晴天25度，接下来应该..."
    observation_str = f"Observation: {observation}"
    print(f"{observation_str}\n" + "="*40)
    prompt_history.append(observation_str)
