"""
MCP服务器测试
"""

import pytest
import json
from mcp_agent_server.server import MCPAgentServer, MCPRequest, MCPResponse


class TestMCPServer:
    """测试MCP服务器"""
    
    def setup_method(self):
        """每个测试前创建服务器实例"""
        self.server = MCPAgentServer()
    
    @pytest.mark.asyncio
    async def test_initialize(self):
        """测试初始化请求"""
        
        request = MCPRequest(
            id=1,
            method="initialize",
            params={
                "protocolVersion": "2024-11-05",
                "clientInfo": {
                    "name": "test-client",
                    "version": "1.0.0"
                }
            }
        )
        
        response = await self.server.handle_request(request)
        
        assert response.error is None
        assert response.result is not None
        assert "protocolVersion" in response.result
        assert "serverInfo" in response.result
        assert response.result["serverInfo"]["name"] == "mcp-agent-server"
    
    @pytest.mark.asyncio
    async def test_tools_list(self):
        """测试工具列表请求"""
        
        request = MCPRequest(
            id=2,
            method="tools/list",
            params={}
        )
        
        response = await self.server.handle_request(request)
        
        assert response.error is None
        assert response.result is not None
        assert "tools" in response.result
        assert isinstance(response.result["tools"], list)
        
        # 检查是否包含内置工具
        tool_names = [t["name"] for t in response.result["tools"]]
        assert "echo" in tool_names
        assert "get_current_time" in tool_names
    
    @pytest.mark.asyncio
    async def test_tools_call_echo(self):
        """测试工具调用 - echo"""
        
        request = MCPRequest(
            id=3,
            method="tools/call",
            params={
                "name": "echo",
                "arguments": {
                    "message": "Hello MCP"
                }
            }
        )
        
        response = await self.server.handle_request(request)
        
        assert response.error is None
        assert response.result is not None
        assert "content" in response.result
        assert len(response.result["content"]) > 0
        assert response.result["content"][0]["type"] == "text"
        assert "Hello MCP" in response.result["content"][0]["text"]
    
    @pytest.mark.asyncio
    async def test_tools_call_not_found(self):
        """测试调用不存在的工具"""
        
        request = MCPRequest(
            id=4,
            method="tools/call",
            params={
                "name": "nonexistent_tool",
                "arguments": {}
            }
        )
        
        response = await self.server.handle_request(request)
        
        # 应该返回错误内容但不是协议级错误
        assert response.result is not None
        assert response.result.get("isError") is True
    
    @pytest.mark.asyncio
    async def test_prompts_list(self):
        """测试提示词列表请求"""
        
        request = MCPRequest(
            id=5,
            method="prompts/list",
            params={}
        )
        
        response = await self.server.handle_request(request)
        
        assert response.error is None
        assert response.result is not None
        assert "prompts" in response.result
        
        prompt_names = [p["name"] for p in response.result["prompts"]]
        assert "code_review" in prompt_names
        assert "summarize" in prompt_names
    
    @pytest.mark.asyncio
    async def test_prompts_get(self):
        """测试获取提示词"""
        
        request = MCPRequest(
            id=6,
            method="prompts/get",
            params={
                "name": "summarize",
                "arguments": {
                    "content": "This is test content."
                }
            }
        )
        
        response = await self.server.handle_request(request)
        
        assert response.error is None
        assert response.result is not None
        assert "messages" in response.result
        assert len(response.result["messages"]) > 0
    
    @pytest.mark.asyncio
    async def test_ping(self):
        """测试ping请求"""
        
        request = MCPRequest(
            id=7,
            method="ping",
            params={}
        )
        
        response = await self.server.handle_request(request)
        
        assert response.error is None
        assert response.result == {}
    
    @pytest.mark.asyncio
    async def test_method_not_found(self):
        """测试未知方法"""
        
        request = MCPRequest(
            id=8,
            method="unknown/method",
            params={}
        )
        
        response = await self.server.handle_request(request)
        
        assert response.error is not None
        assert response.error["code"] == -32601
        assert "not found" in response.error["message"].lower()
    
    @pytest.mark.asyncio
    async def test_resources_list(self):
        """测试资源列表请求"""
        
        request = MCPRequest(
            id=9,
            method="resources/list",
            params={}
        )
        
        response = await self.server.handle_request(request)
        
        assert response.error is None
        assert response.result is not None
        assert "resources" in response.result


class TestMCPModels:
    """测试MCP数据模型"""
    
    def test_request_model(self):
        """测试请求模型"""
        
        request = MCPRequest(
            id=1,
            method="test",
            params={"key": "value"}
        )
        
        assert request.jsonrpc == "2.0"
        assert request.id == 1
        assert request.method == "test"
        assert request.params == {"key": "value"}
    
    def test_response_model(self):
        """测试响应模型"""
        
        response = MCPResponse(
            id=1,
            result={"status": "ok"}
        )
        
        assert response.jsonrpc == "2.0"
        assert response.id == 1
        assert response.result == {"status": "ok"}
        assert response.error is None
    
    def test_error_response(self):
        """测试错误响应"""
        
        response = MCPResponse(
            id=1,
            error={
                "code": -32600,
                "message": "Invalid Request"
            }
        )
        
        assert response.result is None
        assert response.error["code"] == -32600


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
