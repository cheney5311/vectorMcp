"""
工具模块测试
"""

import pytest
import asyncio
from mcp_agent_server.tools import (
    ToolRegistry, 
    ToolParameter, 
    ToolDefinition,
    tool_registry
)


class TestToolRegistry:
    """测试工具注册表"""
    
    def setup_method(self):
        """每个测试前创建新的注册表"""
        self.registry = ToolRegistry()
    
    def test_register_decorator(self):
        """测试装饰器注册"""
        
        @self.registry.register(
            name="test_tool",
            description="A test tool",
            parameters=[
                ToolParameter(name="arg1", type="string", description="First arg")
            ]
        )
        async def test_tool(arg1: str) -> str:
            return f"Result: {arg1}"
        
        assert "test_tool" in self.registry.list_tools()
        tool = self.registry.get_tool("test_tool")
        assert tool is not None
        assert tool.description == "A test tool"
    
    def test_register_tool_direct(self):
        """测试直接注册工具"""
        
        async def handler(x: int) -> int:
            return x * 2
        
        tool = ToolDefinition(
            name="direct_tool",
            description="Direct registration",
            handler=handler,
            parameters=[
                ToolParameter(name="x", type="integer", description="Input")
            ]
        )
        
        self.registry.register_tool(tool)
        assert "direct_tool" in self.registry.list_tools()
    
    def test_unregister(self):
        """测试注销工具"""
        
        @self.registry.register(name="temp_tool")
        async def temp_tool():
            pass
        
        assert "temp_tool" in self.registry.list_tools()
        self.registry.unregister("temp_tool")
        assert "temp_tool" not in self.registry.list_tools()
    
    def test_to_openai_format(self):
        """测试OpenAI格式转换"""
        
        @self.registry.register(
            name="format_test",
            description="Format test",
            parameters=[
                ToolParameter(name="name", type="string", description="Name", required=True),
                ToolParameter(name="age", type="integer", description="Age", required=False)
            ]
        )
        async def format_test(name: str, age: int = 0):
            pass
        
        tools = self.registry.to_openai_format()
        assert len(tools) == 1
        
        tool = tools[0]
        assert tool["type"] == "function"
        assert tool["function"]["name"] == "format_test"
        assert "name" in tool["function"]["parameters"]["properties"]
        assert "name" in tool["function"]["parameters"]["required"]
        assert "age" not in tool["function"]["parameters"]["required"]
    
    def test_to_mcp_format(self):
        """测试MCP格式转换"""
        
        @self.registry.register(
            name="mcp_test",
            description="MCP test",
            parameters=[
                ToolParameter(name="query", type="string", description="Query")
            ]
        )
        async def mcp_test(query: str):
            pass
        
        tools = self.registry.to_mcp_format()
        assert len(tools) == 1
        
        tool = tools[0]
        assert tool["name"] == "mcp_test"
        assert "inputSchema" in tool
        assert tool["inputSchema"]["type"] == "object"


class TestToolExecution:
    """测试工具执行"""
    
    def setup_method(self):
        self.registry = ToolRegistry()
    
    @pytest.mark.asyncio
    async def test_execute_async_tool(self):
        """测试异步工具执行"""
        
        @self.registry.register(name="async_tool")
        async def async_tool(value: str) -> str:
            return f"Async: {value}"
        
        result = await self.registry.execute("async_tool", {"value": "test"})
        assert result == "Async: test"
    
    @pytest.mark.asyncio
    async def test_execute_sync_tool(self):
        """测试同步工具执行"""
        
        @self.registry.register(name="sync_tool")
        def sync_tool(value: str) -> str:
            return f"Sync: {value}"
        
        result = await self.registry.execute("sync_tool", {"value": "test"})
        assert result == "Sync: test"
    
    @pytest.mark.asyncio
    async def test_execute_not_found(self):
        """测试执行不存在的工具"""
        
        with pytest.raises(ValueError, match="Tool not found"):
            await self.registry.execute("nonexistent", {})


class TestBuiltinTools:
    """测试内置工具"""
    
    @pytest.mark.asyncio
    async def test_echo_tool(self):
        """测试echo工具"""
        
        result = await tool_registry.execute("echo", {"message": "Hello"})
        assert result == "Echo: Hello"
    
    @pytest.mark.asyncio
    async def test_get_current_time(self):
        """测试获取时间工具"""
        
        result = await tool_registry.execute("get_current_time", {})
        # 应该返回ISO格式的时间字符串
        assert "T" in result  # ISO格式包含T
        assert "-" in result  # 日期分隔符


class TestParameterInference:
    """测试参数推断"""
    
    def setup_method(self):
        self.registry = ToolRegistry()
    
    def test_infer_string_param(self):
        """测试字符串参数推断"""
        
        @self.registry.register(name="infer_test")
        async def infer_test(name: str):
            pass
        
        tool = self.registry.get_tool("infer_test")
        assert len(tool.parameters) == 1
        assert tool.parameters[0].type == "string"
        assert tool.parameters[0].required is True
    
    def test_infer_optional_param(self):
        """测试可选参数推断"""
        
        @self.registry.register(name="optional_test")
        async def optional_test(name: str, count: int = 10):
            pass
        
        tool = self.registry.get_tool("optional_test")
        assert len(tool.parameters) == 2
        assert tool.parameters[1].required is False
        assert tool.parameters[1].default == 10
    
    def test_infer_multiple_types(self):
        """测试多种类型参数推断"""
        
        @self.registry.register(name="multi_type")
        async def multi_type(
            text: str,
            count: int,
            ratio: float,
            enabled: bool,
            items: list,
            config: dict
        ):
            pass
        
        tool = self.registry.get_tool("multi_type")
        types = {p.name: p.type for p in tool.parameters}
        
        assert types["text"] == "string"
        assert types["count"] == "integer"
        assert types["ratio"] == "number"
        assert types["enabled"] == "boolean"
        assert types["items"] == "array"
        assert types["config"] == "object"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
