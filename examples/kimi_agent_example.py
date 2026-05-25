"""
Kimi Agent SDK 使用示例

展示如何使用MCP服务器集成的Kimi Agent SDK能力

参考: https://github.com/MoonshotAI/kimi-agent-sdk
"""

import asyncio
import sys
import os

# 添加src到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from mcp_agent_server import KimiAgentClient, get_kimi_client
from mcp_agent_server.kimi_client import KimiConfig, KimiMessage


async def basic_chat_example():
    """基础对话示例"""
    print("=" * 50)
    print("基础对话示例")
    print("=" * 50)
    
    client = get_kimi_client()
    
    response = await client.chat(
        "请解释什么是MCP（Model Context Protocol）协议？"
    )
    
    print(f"Response: {response.content}")
    print()


async def chat_with_history_example():
    """带历史记录的对话示例"""
    print("=" * 50)
    print("多轮对话示例")
    print("=" * 50)
    
    client = get_kimi_client()
    
    # 第一轮
    history = []
    
    response1 = await client.chat(
        "我想学习Python，应该从哪里开始？",
        history=history
    )
    print(f"Q1: 我想学习Python，应该从哪里开始？")
    print(f"A1: {response1.content[:200]}...")
    
    # 添加到历史
    history.append(KimiMessage(role="user", content="我想学习Python，应该从哪里开始？"))
    history.append(KimiMessage(role="assistant", content=response1.content))
    
    # 第二轮
    response2 = await client.chat(
        "有什么推荐的学习资源吗？",
        history=history
    )
    print(f"\nQ2: 有什么推荐的学习资源吗？")
    print(f"A2: {response2.content[:200]}...")
    print()


async def stream_chat_example():
    """流式对话示例"""
    print("=" * 50)
    print("流式对话示例")
    print("=" * 50)
    
    client = get_kimi_client()
    
    print("Q: 用Python写一个快速排序算法")
    print("A: ", end="", flush=True)
    
    async for chunk in client.stream_chat(
        "用Python写一个快速排序算法，并解释原理"
    ):
        print(chunk, end="", flush=True)
    
    print("\n")


async def run_task_example():
    """运行任务示例"""
    print("=" * 50)
    print("Agent任务示例")
    print("=" * 50)
    
    client = get_kimi_client()
    
    result = await client.run_task(
        "分析一下Python中的装饰器模式，并给出实际应用示例",
        auto_approve=True,
        max_turns=5
    )
    
    print(f"Status: {result.get('status')}")
    print(f"Turns: {result.get('turns')}")
    print(f"Result: {result.get('result', '')[:500]}...")
    print()


async def custom_tool_example():
    """自定义工具示例"""
    print("=" * 50)
    print("自定义工具示例")
    print("=" * 50)
    
    client = get_kimi_client()
    
    # 注册自定义工具
    def get_weather(city: str) -> str:
        """获取天气（模拟）"""
        return f"{city}今天天气晴朗，温度25°C"
    
    def calculate(expression: str) -> str:
        """计算表达式"""
        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return str(result)
        except:
            return "计算错误"
    
    client.register_tool("get_weather", get_weather, "获取指定城市的天气")
    client.register_tool("calculate", calculate, "计算数学表达式")
    
    print("已注册自定义工具: get_weather, calculate")
    print()


async def code_analysis_example():
    """代码分析示例"""
    print("=" * 50)
    print("代码分析示例")
    print("=" * 50)
    
    code = '''
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

# 计算前10个斐波那契数
for i in range(10):
    print(fibonacci(i))
'''
    
    client = get_kimi_client()
    
    response = await client.chat(
        f"请分析以下代码的性能问题并给出优化建议：\n\n```python\n{code}\n```",
        system_prompt="你是一个专业的代码审查专家，擅长发现性能问题并提供优化方案。"
    )
    
    print(f"代码分析结果:\n{response.content}")
    print()


async def use_mcp_tools_example():
    """使用MCP工具的示例"""
    print("=" * 50)
    print("MCP工具调用示例")
    print("=" * 50)
    
    from mcp_agent_server.tools import tool_registry
    
    # 列出所有Kimi相关工具
    kimi_tools = [t for t in tool_registry.list_tools() if t.startswith("kimi_")]
    print(f"可用的Kimi工具: {kimi_tools}")
    
    # 调用kimi_chat工具
    result = await tool_registry.execute(
        "kimi_chat",
        {"message": "你好，介绍一下你自己"}
    )
    print(f"\nkimi_chat结果: {result[:200]}...")
    print()


async def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("   Kimi Agent SDK 集成示例")
    print("   参考: https://github.com/MoonshotAI/kimi-agent-sdk")
    print("=" * 60 + "\n")
    
    client = get_kimi_client()
    
    if not client.is_available:
        print("⚠️  Kimi Agent SDK 未安装")
        print("   请运行: pip install kimi-agent-sdk")
        print("   或参考: https://github.com/MoonshotAI/kimi-agent-sdk")
        print("\n   以下示例将使用CLI回退模式运行...")
        print()
    else:
        print("✅ Kimi Agent SDK 已就绪\n")
    
    try:
        # 运行各个示例
        await basic_chat_example()
        await chat_with_history_example()
        await stream_chat_example()
        await run_task_example()
        await custom_tool_example()
        await code_analysis_example()
        await use_mcp_tools_example()
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        print("   请确保已正确安装和配置Kimi Agent SDK")


if __name__ == "__main__":
    asyncio.run(main())
