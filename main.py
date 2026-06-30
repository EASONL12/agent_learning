from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI


# ============================================================
# 1. 加载 .env 文件
# ------------------------------------------------------------
# .env 里应该写：
# DEEPSEEK_API_KEY=你的 key
#
# load_dotenv() 会读取 .env 文件，把 DEEPSEEK_API_KEY 加载到环境变量中。
# LangChain 调用 DeepSeek 模型时，会自动读取这个环境变量。
# ============================================================

load_dotenv()


# ============================================================
# 2. 工具一：列出 Python 文件
# ------------------------------------------------------------
# 这个工具会真实扫描你的本地目录。
#
# 注意：
# - 函数体是真实 Python 代码
# - docstring 是给模型看的中文说明
# - @tool 是把普通 Python 函数注册成 Agent 工具
# ============================================================

@tool
def list_py_files(project_path: str) -> str:
    """列出指定项目目录下的 Python 文件。

    Args:
        project_path: 要扫描的项目根目录路径。例如 "." 表示当前目录。

    Returns:
        返回项目中最多 200 个 Python 文件路径。
    """
    root = Path(project_path)

    if not root.exists():
        return f"项目路径不存在：{project_path}"

    files = list(root.rglob("*.py"))

    if not files:
        return f"没有在该目录下找到 Python 文件：{project_path}"

    return "\n".join(str(file) for file in files[:200])


# ============================================================
# 3. 工具二：读取文本文件
# ------------------------------------------------------------
# 这个工具会真实读取某个文件的内容。
# Agent 通常会先找到文件，再调用这个工具读取代码。
# ============================================================

@tool
def read_text_file(file_path: str) -> str:
    """读取一个文本文件的内容。

    Args:
        file_path: 要读取的文本文件路径。

    Returns:
        返回文件内容，最多返回前 12000 个字符。
    """
    path = Path(file_path)

    if not path.exists():
        return f"文件不存在：{file_path}"

    if not path.is_file():
        return f"这不是一个文件：{file_path}"

    text = path.read_text(encoding="utf-8", errors="ignore")

    return text[:12000]


# ============================================================
# 4. 工具三：搜索关键词
# ------------------------------------------------------------
# 这个工具会真实遍历 Python 文件，搜索关键词。
#
# 它返回：
# - 文件路径
# - 命中行号
# - 命中行附近上下文
# ============================================================

@tool
def search_keyword(project_path: str, keyword: str) -> str:
    """在指定项目目录下的 Python 文件中搜索关键词，并返回命中位置和上下文。

    Args:
        project_path: 要搜索的项目根目录路径。例如 "." 表示当前目录。
        keyword: 要搜索的关键词。例如 agent、create_agent、tool、invoke、stream。

    Returns:
        返回最多 30 个命中结果，每个结果包含文件路径、命中行号和上下文。
    """
    root = Path(project_path)

    if not root.exists():
        return f"项目路径不存在：{project_path}"

    results = []

    for file in root.rglob("*.py"):
        try:
            lines = file.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception as e:
            results.append(f"读取文件失败：{file}，错误：{e}")
            continue

        for line_number, line in enumerate(lines, start=1):
            if keyword in line:
                start = max(1, line_number - 2)
                end = min(len(lines), line_number + 2)

                snippet_lines = []

                for current_line_number in range(start, end + 1):
                    current_line = lines[current_line_number - 1]
                    snippet_lines.append(
                        f"{current_line_number}: {current_line}"
                    )

                result = (
                    f"\n文件：{file}\n"
                    f"命中行：{line_number}\n"
                    + "\n".join(snippet_lines)
                )

                results.append(result)

                # 一个文件只记录第一次命中，避免输出太长
                break

    if not results:
        return f"没有在 Python 文件中找到关键词：{keyword}"

    return "\n---\n".join(results[:30])


# ============================================================
# 5. 工具四：按文件名查找文件
# ------------------------------------------------------------
# 这个工具搜索的是文件路径/文件名，不搜索文件内容。
# ============================================================

@tool
def find_files_by_name(project_path: str, name_keyword: str) -> str:
    """根据文件名或文件路径中的关键词查找文件。

    Args:
        project_path: 要搜索的项目根目录路径。例如 "." 表示当前目录。
        name_keyword: 文件名或路径中应该包含的关键词。例如 main、agent、test。

    Returns:
        返回最多 100 个匹配的文件路径。
    """
    root = Path(project_path)

    if not root.exists():
        return f"项目路径不存在：{project_path}"

    matches = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        if name_keyword.lower() in str(path).lower():
            matches.append(str(path))

    if not matches:
        return f"没有找到文件名或路径包含该关键词的文件：{name_keyword}"

    return "\n".join(matches[:100])


# ============================================================
# 6. 注册工具
# ------------------------------------------------------------
# 这些就是 Agent 能使用的全部工具。
# Agent 不能越过这些工具直接操作你的电脑。
# ============================================================

tools = [
    list_py_files,
    read_text_file,
    search_keyword,
    find_files_by_name,
]


# ============================================================
# 7. 创建 Agent
# ------------------------------------------------------------
# system_prompt 是给模型看的中文总规则。
# 它告诉模型应该怎么使用工具、怎么回答。
# ============================================================

import os

llm = ChatOpenAI(
    model="deepseek-v4-flash",
    base_url="https://api.deepseek.com",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
)

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "你是一个严谨的 Python 项目代码分析 Agent。"
        "你可以通过工具列出文件、搜索关键词、读取文件。"
        "你必须先调用工具获取真实文件信息，然后再分析。"
        "你不能凭空猜测项目内容。"
        "如果没有找到证据，要明确说明没有找到。"
        "回答必须使用中文。"
        "回答时要说明：你调用了哪些工具、搜索了哪些关键词、读取了哪些文件、得出了什么结论。"
    ),
)


# ============================================================
# 8. 主程序入口
# ------------------------------------------------------------
# 这里给 Agent 一个更通用的任务：
# 分析当前项目中和 LangChain Agent 相关的代码。
#
# "." 表示当前目录。
# 所以你只要在 deepagents-lab 目录下运行：
# uv run python main.py
# 它就会分析当前这个项目。
# ============================================================

if __name__ == "__main__":
    user_input = """
请分析当前项目 "." 里面和 LangChain Agent 相关的代码。

请按照下面步骤执行：

1. 先列出当前项目中的 Python 文件。

2. 搜索这些关键词：
   - create_agent
   - @tool
   - agent.invoke
   - agent.stream
   - system_prompt
   - messages

3. 读取最相关的 Python 文件。

4. 最终回答必须包含：
   - 找到了哪些文件
   - 哪些代码定义了工具
   - 哪些代码创建了 Agent
   - 哪些代码负责运行 Agent
   - agent.invoke 和 agent.stream 分别在哪里出现
   - 你是根据哪些工具结果判断的

注意：
不要凭空猜测。
必须基于工具返回的真实内容回答。
"""

    # ------------------------------------------------------------
    # 方式一：一次性运行，只看最终答案
    # ------------------------------------------------------------

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": user_input,
                }
            ]
        }
    )

    final_message = result["messages"][-1]

    print("\n========== Agent 最终回答 ==========\n")
    print(final_message.content)