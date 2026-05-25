"""
自定义工具示例 - 展示如何扩展MCP服务器的工具

使用方式：
    cd /root/aaa/mcp
    PYTHONPATH=src python examples/custom_tools.py
"""

import base64
import hashlib
import json
import os
import sys
from typing import Optional

import httpx

# 添加src目录到Python路径，确保可以导入mcp_agent_server
_src_path = os.path.join(os.path.dirname(__file__), '..', 'src')
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

# pylint: disable=wrong-import-position,import-error
from mcp_agent_server.tools import tool_registry, ToolParameter  # noqa: E402
from mcp_agent_server.agent_client import AgentClient, AgentMessage  # noqa: E402
# pylint: enable=wrong-import-position,import-error


# ============ 网络相关工具 ============

@tool_registry.register(
    name="http_get",
    description="发送HTTP GET请求",
    parameters=[
        ToolParameter(name="url", type="string", description="请求URL"),
        ToolParameter(
            name="headers", type="object",
            description="请求头（可选）", required=False
        ),
    ],
    category="network"
)
async def http_get(url: str, headers: Optional[dict] = None) -> str:
    """发送HTTP GET请求"""
    async with httpx.AsyncClient() as client:
        response = await client.get(url, headers=headers or {})

        return json.dumps({
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "body": response.text[:5000]  # 限制返回长度
        }, ensure_ascii=False, indent=2)


@tool_registry.register(
    name="http_post",
    description="发送HTTP POST请求",
    parameters=[
        ToolParameter(name="url", type="string", description="请求URL"),
        ToolParameter(name="data", type="object", description="请求数据"),
        ToolParameter(
            name="headers", type="object",
            description="请求头（可选）", required=False
        ),
    ],
    category="network"
)
async def http_post(url: str, data: dict, headers: Optional[dict] = None) -> str:
    """发送HTTP POST请求"""
    async with httpx.AsyncClient() as client:
        response = await client.post(url, json=data, headers=headers or {})

        return json.dumps({
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "body": response.text[:5000]
        }, ensure_ascii=False, indent=2)


# ============ 数据处理工具 ============

@tool_registry.register(
    name="json_format",
    description="格式化JSON字符串",
    parameters=[
        ToolParameter(
            name="json_string", type="string",
            description="要格式化的JSON字符串"
        ),
        ToolParameter(
            name="indent", type="integer",
            description="缩进空格数", required=False
        ),
    ],
    category="data"
)
async def json_format(json_string: str, indent: int = 2) -> str:
    """格式化JSON"""
    try:
        data = json.loads(json_string)
        return json.dumps(data, ensure_ascii=False, indent=indent)
    except json.JSONDecodeError as e:
        return f"Error: Invalid JSON - {e}"


@tool_registry.register(
    name="base64_encode",
    description="Base64编码",
    parameters=[
        ToolParameter(name="text", type="string", description="要编码的文本"),
    ],
    category="data"
)
async def base64_encode_tool(text: str) -> str:
    """Base64编码"""
    return base64.b64encode(text.encode()).decode()


@tool_registry.register(
    name="base64_decode",
    description="Base64解码",
    parameters=[
        ToolParameter(
            name="encoded", type="string",
            description="要解码的Base64字符串"
        ),
    ],
    category="data"
)
async def base64_decode_tool(encoded: str) -> str:
    """Base64解码"""
    try:
        return base64.b64decode(encoded).decode()
    except (ValueError, UnicodeDecodeError) as e:
        return f"Error: {e}"


# ============ 计算工具 ============

def _safe_eval_math(expression: str) -> float:
    """安全的数学表达式求值，不使用eval"""
    # 简单的数学表达式解析器
    import ast
    import operator

    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def _eval_node(node):
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            return operators[type(node.op)](left, right)
        elif isinstance(node, ast.UnaryOp):
            operand = _eval_node(node.operand)
            return operators[type(node.op)](operand)
        else:
            raise ValueError(f"Unsupported operation: {type(node).__name__}")

    tree = ast.parse(expression, mode='eval')
    return _eval_node(tree.body)


@tool_registry.register(
    name="calculate",
    description="执行数学计算（支持基本运算）",
    parameters=[
        ToolParameter(
            name="expression", type="string",
            description="数学表达式，如 '2 + 3 * 4'"
        ),
    ],
    category="math"
)
async def calculate(expression: str) -> str:
    """安全的数学计算"""
    # 只允许安全的字符
    allowed_chars = set("0123456789+-*/().% ")
    if not all(c in allowed_chars for c in expression):
        return "Error: Expression contains invalid characters"

    try:
        result = _safe_eval_math(expression)
        return str(result)
    except (ValueError, SyntaxError, TypeError, ZeroDivisionError) as e:
        return f"Error: {e}"


@tool_registry.register(
    name="hash_text",
    description="计算文本的哈希值",
    parameters=[
        ToolParameter(
            name="text", type="string",
            description="要计算哈希的文本"
        ),
        ToolParameter(
            name="algorithm", type="string",
            description="哈希算法",
            enum=["md5", "sha1", "sha256", "sha512"]
        ),
    ],
    category="crypto"
)
async def hash_text(text: str, algorithm: str = "sha256") -> str:
    """计算哈希值"""
    hash_funcs = {
        "md5": hashlib.md5,
        "sha1": hashlib.sha1,
        "sha256": hashlib.sha256,
        "sha512": hashlib.sha512
    }

    func = hash_funcs.get(algorithm)
    if not func:
        return f"Error: Unknown algorithm {algorithm}"

    return func(text.encode()).hexdigest()


# ============ Agent增强工具 ============

@tool_registry.register(
    name="agent_translate",
    description="使用AI翻译文本",
    parameters=[
        ToolParameter(name="text", type="string", description="要翻译的文本"),
        ToolParameter(
            name="target_language", type="string",
            description="目标语言"
        ),
        ToolParameter(
            name="source_language", type="string",
            description="源语言（可选，自动检测）", required=False
        ),
    ],
    category="agent"
)
async def agent_translate(
    text: str,
    target_language: str,
    source_language: Optional[str] = None
) -> str:
    """使用Agent翻译文本"""
    client = AgentClient()
    if not client.is_available:
        return "Error: No agent client available. Please configure API keys."

    source_hint = f"从{source_language}" if source_language else ""
    prompt = f"请{source_hint}将以下文本翻译成{target_language}，只返回翻译结果：\n\n{text}"

    messages = [AgentMessage(role="user", content=prompt)]
    response = await client.chat(messages)
    return response.content


@tool_registry.register(
    name="agent_generate_code",
    description="使用AI生成代码",
    parameters=[
        ToolParameter(
            name="description", type="string",
            description="代码功能描述"
        ),
        ToolParameter(name="language", type="string", description="编程语言"),
        ToolParameter(
            name="style", type="string",
            description="代码风格要求（可选）", required=False
        ),
    ],
    category="agent"
)
async def agent_generate_code(
    description: str,
    language: str,
    style: Optional[str] = None
) -> str:
    """使用Agent生成代码"""
    client = AgentClient()
    if not client.is_available:
        return "Error: No agent client available. Please configure API keys."

    style_hint = f"\n代码风格要求：{style}" if style else ""
    prompt = f"""请使用{language}编写以下功能的代码：

{description}
{style_hint}

请提供完整、可运行的代码，并添加必要的注释。"""

    messages = [AgentMessage(role="user", content=prompt)]
    response = await client.chat(messages)
    return response.content


if __name__ == "__main__":
    # 测试工具注册
    print("Registered tools:")
    for tool_name in tool_registry.list_tools():
        print(f"  - {tool_name}")
