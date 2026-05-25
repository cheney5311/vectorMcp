"""
Kimi Agent SDK 客户端测试
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from mcp_agent_server.kimi_client import (
    KimiAgentClient,
    KimiConfig,
    KimiMessage,
    KimiResponse,
    get_kimi_client,
)


class TestKimiConfig:
    """测试Kimi配置"""
    
    def test_default_config(self):
        """测试默认配置"""
        config = KimiConfig()
        assert config.cli_path == "kimi"
        assert config.timeout == 300
        assert config.debug is False
    
    def test_custom_config(self):
        """测试自定义配置"""
        config = KimiConfig(
            cli_path="/usr/local/bin/kimi",
            working_dir="/tmp",
            debug=True,
            timeout=600
        )
        assert config.cli_path == "/usr/local/bin/kimi"
        assert config.working_dir == "/tmp"
        assert config.debug is True
        assert config.timeout == 600


class TestKimiMessage:
    """测试Kimi消息模型"""
    
    def test_message_creation(self):
        """测试消息创建"""
        msg = KimiMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"


class TestKimiResponse:
    """测试Kimi响应模型"""
    
    def test_response_creation(self):
        """测试响应创建"""
        response = KimiResponse(content="Hello", finish_reason="stop")
        assert response.content == "Hello"
        assert response.finish_reason == "stop"
        assert response.tool_calls is None
    
    def test_response_with_tool_calls(self):
        """测试带工具调用的响应"""
        from mcp_agent_server.kimi_client import KimiToolCall
        
        tool_call = KimiToolCall(
            id="call_1",
            name="test_tool",
            arguments={"arg1": "value1"}
        )
        response = KimiResponse(
            content="",
            tool_calls=[tool_call],
            finish_reason="tool_calls"
        )
        assert len(response.tool_calls) == 1
        assert response.tool_calls[0].name == "test_tool"


class TestKimiAgentClient:
    """测试Kimi Agent客户端"""
    
    def test_client_initialization(self):
        """测试客户端初始化"""
        client = KimiAgentClient()
        assert client.config is not None
    
    def test_custom_config(self):
        """测试自定义配置初始化"""
        config = KimiConfig(timeout=600)
        client = KimiAgentClient(config=config)
        assert client.config.timeout == 600
    
    def test_register_tool(self):
        """测试工具注册"""
        client = KimiAgentClient()
        
        def my_tool(x: str) -> str:
            return x
        
        client.register_tool("my_tool", my_tool, "Test tool")
        assert "my_tool" in client._custom_tools
    
    @pytest.mark.asyncio
    async def test_chat_cli_not_found(self):
        """测试CLI不存在的情况"""
        config = KimiConfig(cli_path="/nonexistent/kimi")
        client = KimiAgentClient(config=config)
        
        # 强制使用CLI模式
        client._sdk_available = False
        
        response = await client.chat("test")
        assert "Error" in response.content or "not installed" in response.content.lower()
    
    @pytest.mark.asyncio
    async def test_run_task_simple_mode(self):
        """测试简单模式的任务运行"""
        client = KimiAgentClient()
        client._sdk_available = False
        
        # Mock CLI响应
        with patch.object(client, '_chat_with_cli') as mock_chat:
            mock_chat.return_value = KimiResponse(
                content="Task completed",
                finish_reason="stop"
            )
            
            result = await client.run_task("test task")
            
            assert result["status"] == "completed"
            assert "Task completed" in result["result"]


class TestGlobalClient:
    """测试全局客户端"""
    
    def test_get_kimi_client_singleton(self):
        """测试全局客户端单例"""
        client1 = get_kimi_client()
        client2 = get_kimi_client()
        
        # 应该是同一个实例
        assert client1 is client2


class TestKimiTools:
    """测试Kimi工具"""
    
    @pytest.mark.asyncio
    async def test_kimi_chat_tool(self):
        """测试kimi_chat工具"""
        from mcp_agent_server.tools import tool_registry
        
        # 检查工具已注册
        assert "kimi_chat" in tool_registry.list_tools()
    
    @pytest.mark.asyncio
    async def test_kimi_code_task_tool(self):
        """测试kimi_code_task工具"""
        from mcp_agent_server.tools import tool_registry
        
        assert "kimi_code_task" in tool_registry.list_tools()
    
    @pytest.mark.asyncio
    async def test_kimi_run_agent_tool(self):
        """测试kimi_run_agent工具"""
        from mcp_agent_server.tools import tool_registry
        
        assert "kimi_run_agent" in tool_registry.list_tools()
    
    @pytest.mark.asyncio
    async def test_kimi_file_analysis_tool(self):
        """测试kimi_file_analysis工具"""
        from mcp_agent_server.tools import tool_registry
        
        assert "kimi_file_analysis" in tool_registry.list_tools()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
