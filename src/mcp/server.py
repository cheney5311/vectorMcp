"""
MCP 服务器 - 生产级实现

实现 Model Context Protocol 服务器，整合智能体和技能。
支持多种运行模式：MCP stdio、HTTP API、智能体交互、完整模式。

核心功能：
- MCP 协议实现
- 技能自动注册为工具
- 智能体集成
- 多模式运行
- 生命周期管理
- 命令行支持
"""

import argparse
import asyncio
import json
import logging
import signal
import sys
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Callable, Optional, Dict, List

import aiohttp

from .protocol import (
    MCPRequest,
    MCPResponse,
    MCPErrorCode,
    ToolDefinition,
    ToolParameter,
    PromptDefinition,
    ResourceDefinition,
    ServerCapabilities,
    ServerInfo,
)

logger = logging.getLogger(__name__)


# ========== 服务器配置 ==========

@dataclass
class ServerConfig:
    """
    服务器配置
    
    整合所有运行模式的配置选项
    """
    # 基本信息
    name: str = "mcp-agent-server"
    version: str = "1.0.0"
    description: str = "产业级 MCP + Skills 智能体服务"
    
    # 运行模式: mcp(标准MCP协议), http(HTTP服务), agent(智能体模式), full(完整模式)
    mode: str = "mcp"
    
    # HTTP 配置
    host: str = "localhost"
    port: int = 8080
    
    # 功能开关
    enable_skills: bool = True
    enable_agent: bool = True
    enable_monitoring: bool = True
    enable_langgraph: bool = False
    
    # 网关配置
    enable_auth: bool = False
    enable_rate_limit: bool = False
    api_key: Optional[str] = None
    
    # 智能体配置
    max_iterations: int = 10
    
    # 调试和日志
    debug: bool = False
    log_level: str = "INFO"
    
    # 数据持久化
    data_dir: str = "./data"
    
    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ServerConfig":
        """
        从命令行参数创建配置
        
        Args:
            args: 命令行参数
        
        Returns:
            ServerConfig 实例
        """
        return cls(
            mode=getattr(args, 'mode', 'mcp'),
            host=getattr(args, 'host', 'localhost'),
            port=getattr(args, 'port', 8080),
            enable_skills=not getattr(args, 'no_skills', False),
            enable_agent=not getattr(args, 'no_agent', False),
            enable_monitoring=not getattr(args, 'no_monitoring', False),
            enable_langgraph=getattr(args, 'enable_langgraph', False),
            enable_auth=getattr(args, 'enable_auth', False),
            enable_rate_limit=getattr(args, 'enable_rate_limit', False),
            api_key=getattr(args, 'api_key', None),
            max_iterations=getattr(args, 'max_iterations', 10),
            debug=getattr(args, 'debug', False),
            log_level=getattr(args, 'log_level', 'INFO'),
            data_dir=getattr(args, 'data_dir', './data'),
        )
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "name": self.name,
            "version": self.version,
            "mode": self.mode,
            "host": self.host,
            "port": self.port,
            "enable_skills": self.enable_skills,
            "enable_agent": self.enable_agent,
            "enable_monitoring": self.enable_monitoring,
            "enable_langgraph": self.enable_langgraph,
            "enable_auth": self.enable_auth,
            "enable_rate_limit": self.enable_rate_limit,
            "max_iterations": self.max_iterations,
            "debug": self.debug,
            "log_level": self.log_level,
            "data_dir": self.data_dir,
        }


def setup_logging(level: str = "INFO", debug: bool = False):
    """
    设置日志
    
    Args:
        level: 日志级别
        debug: 是否启用调试模式
    """
    log_level = logging.DEBUG if debug else getattr(logging, level.upper(), logging.INFO)
    
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        stream=sys.stderr
    )


def parse_args(args: Optional[list] = None) -> argparse.Namespace:
    """
    解析命令行参数
    
    Args:
        args: 命令行参数列表（None 则使用 sys.argv）
    
    Returns:
        解析后的参数
    """
    parser = argparse.ArgumentParser(
        description="MCP + Skills 智能体服务"
    )

    # 服务模式
    parser.add_argument(
        "--mode",
        choices=["mcp", "http", "agent", "full"],
        default="mcp",
        help="服务模式: mcp(标准MCP协议), http(HTTP服务), agent(智能体模式), full(完整模式)"
    )

    # 通用选项
    parser.add_argument("--debug", action="store_true", help="启用调试模式")
    parser.add_argument("--log-level", default="INFO", help="日志级别")

    # HTTP 服务选项
    parser.add_argument("--host", default="localhost", help="HTTP服务地址")
    parser.add_argument("--port", type=int, default=8080, help="HTTP服务端口")

    # 网关选项
    parser.add_argument("--enable-auth", action="store_true", help="启用认证")
    parser.add_argument("--enable-rate-limit", action="store_true", help="启用限流")
    parser.add_argument("--api-key", type=str, help="API密钥")

    # 功能开关
    parser.add_argument("--no-skills", action="store_true", help="禁用内置技能")
    parser.add_argument("--no-agent", action="store_true", help="禁用智能体功能")
    parser.add_argument("--no-monitoring", action="store_true", help="禁用监控")
    parser.add_argument("--enable-langgraph", action="store_true", help="启用 LangGraph 集成")
    parser.add_argument("--max-iterations", type=int, default=10, help="最大迭代次数")
    parser.add_argument("--data-dir", default="./data", help="数据持久化目录")

    return parser.parse_args(args)


# ========== 提示词与资源管理 ==========

class PromptSource(str, Enum):
    """提示词来源"""
    STATIC = "static"  # 静态内容
    FILE = "file"      # 本地文件
    URL = "url"        # 远程URL


@dataclass
class PromptMetadata:
    """提示词元数据"""
    name: str
    description: str = ""
    arguments: list[dict] = field(default_factory=list)
    source: PromptSource = PromptSource.STATIC
    content: Optional[str] = None  # 模板内容 或 文件路径 或 URL
    
    def to_dict(self):
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data):
        if 'source' in data:
            data['source'] = PromptSource(data['source'])
        return cls(**data)


class PromptManager:
    """提示词管理器：支持持久化、文件加载、URL加载"""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.prompts_file = self.data_dir / "prompts.json"
        self._metadata: Dict[str, PromptMetadata] = {}
        self._cache: Dict[str, str] = {}  # 内容缓存
        
    async def initialize(self):
        """初始化：加载持久化数据"""
        if not self.data_dir.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
        await self._load_registry()
        
    async def _load_registry(self):
        """加载注册表"""
        if not self.prompts_file.exists():
            return
            
        try:
            content = await asyncio.to_thread(self.prompts_file.read_text, encoding='utf-8')
            data = json.loads(content)
            for name, meta in data.items():
                self._metadata[name] = PromptMetadata.from_dict(meta)
            logger.info("Loaded %d prompts from persistence", len(self._metadata))
        except Exception as e:
            logger.error("Failed to load prompts registry: %s", e)

    async def _save_registry(self):
        """保存注册表"""
        try:
            data = {name: meta.to_dict() for name, meta in self._metadata.items()}
            content = json.dumps(data, indent=2, ensure_ascii=False)
            await asyncio.to_thread(self.prompts_file.write_text, content, encoding='utf-8')
        except Exception as e:
            logger.error("Failed to save prompts registry: %s", e)

    async def register(
        self, 
        name: str, 
        description: str = "", 
        arguments: list[dict] = None,
        content: str = "",
        source: PromptSource = PromptSource.STATIC,
        persist: bool = True
    ):
        """注册提示词"""
        meta = PromptMetadata(
            name=name,
            description=description,
            arguments=arguments or [],
            source=source,
            content=content
        )
        self._metadata[name] = meta
        
        # 清除缓存
        if name in self._cache:
            del self._cache[name]
            
        if persist:
            await self._save_registry()
            
    async def get_content(self, name: str) -> str:
        """获取提示词内容"""
        if name not in self._metadata:
            raise ValueError(f"Prompt not found: {name}")
            
        meta = self._metadata[name]
        
        # 检查缓存
        if name in self._cache:
            return self._cache[name]
            
        content = ""
        if meta.source == PromptSource.STATIC:
            content = meta.content or ""
        elif meta.source == PromptSource.FILE:
            file_path = Path(meta.content)
            if not file_path.is_absolute():
                # 相对路径相对于 data_dir
                file_path = self.data_dir / file_path
            
            if file_path.exists():
                content = await asyncio.to_thread(file_path.read_text, encoding='utf-8')
            else:
                raise ValueError(f"Prompt file not found: {file_path}")
        elif meta.source == PromptSource.URL:
            async with aiohttp.ClientSession() as session:
                async with session.get(meta.content) as resp:
                    resp.raise_for_status()
                    content = await resp.text()
        
        self._cache[name] = content
        return content

    def get_metadata(self, name: str) -> Optional[PromptMetadata]:
        return self._metadata.get(name)

    def list_prompts(self) -> list[PromptMetadata]:
        return list(self._metadata.values())


class ResourceManager:
    """资源管理器"""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.resources_file = self.data_dir / "resources.json"
        self._resources: Dict[str, ResourceDefinition] = {}
        self._handlers: Dict[str, Callable] = {}
        
    async def initialize(self):
        if not self.data_dir.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
        # 可以在这里实现资源的持久化加载
        
    def register(
        self,
        uri: str,
        handler: Callable,
        name: str = "",
        description: str = "",
        mime_type: str = "text/plain"
    ):
        resource_def = ResourceDefinition(
            uri=uri,
            name=name or uri,
            description=description,
            mime_type=mime_type
        )
        self._resources[uri] = resource_def
        self._handlers[uri] = handler
        
    def get_definition(self, uri: str) -> Optional[ResourceDefinition]:
        return self._resources.get(uri)
        
    def get_handler(self, uri: str) -> Optional[Callable]:
        return self._handlers.get(uri)
        
    def list_resources(self) -> list[ResourceDefinition]:
        return list(self._resources.values())


class MCPServer:
    """
    MCP 服务器
    
    实现标准 MCP 协议，支持：
    - Tool 调用
    - Prompt 管理
    - Resource 访问
    - Agent 集成
    - 多模式运行
    - 生命周期管理
    """
    
    def __init__(
        self,
        name: str = "mcp-agent-server",
        version: str = "1.0.0",
        config: Optional[ServerConfig] = None
    ):
        """
        初始化
        
        Args:
            name: 服务器名称
            version: 服务器版本
            config: 服务器配置
        """
        self.config = config or ServerConfig(name=name, version=version)
        self.server_info = ServerInfo(name=name, version=version)
        self.capabilities = ServerCapabilities()
        
        # 注册表
        self._tools: dict[str, tuple[ToolDefinition, Callable]] = {}
        # prompt 和 resource 将委托给管理器
        self._prompt_manager = PromptManager(self.config.data_dir)
        self._resource_manager = ResourceManager(self.config.data_dir)
        
        # 本地处理器（用于代码注册的动态 prompt/resource）
        self._local_prompt_handlers: dict[str, Callable] = {}
        # self._resources: dict[str, tuple[ResourceDefinition, Callable]] = {}
        
        # 方法处理器
        self._handlers: dict[str, Callable] = {}
        self._setup_handlers()
        
        # 初始化状态
        self._initialized = False
        self._components_initialized = False
        self._is_running = False
        
        # 组件引用
        self._context_manager = None
        self._monitoring = None
        self._skill_registry = None
        self._langgraph_builder = None
        self._http_server = None
        self._gateway = None
        
        # 停止事件
        self._stop_event = asyncio.Event()
        
        logger.info("MCP Server created: %s v%s", name, version)

    # ========== 生命周期管理 ==========

    async def initialize(self):
        """
        初始化核心组件
        
        根据配置初始化：
        - 上下文管理器
        - 监控系统
        - 技能注册中心
        - LangGraph（可选）
        """
        if self._components_initialized:
            return
        
        logger.info("Initializing MCP Server components...")
        
        # 初始化管理器
        await self._prompt_manager.initialize()
        await self._resource_manager.initialize()
        
        # 初始化上下文管理器
        try:
            from common.context import get_context_manager
            self._context_manager = get_context_manager()
            await self._context_manager.start()
            logger.info("Context manager initialized")
        except ImportError as e:
            logger.warning("Context manager not available: %s", e)
        
        # 初始化监控
        if self.config.enable_monitoring:
            try:
                from common.monitoring import get_monitoring
                self._monitoring = get_monitoring()
                logger.info("Monitoring initialized")
            except ImportError as e:
                logger.warning("Monitoring not available: %s", e)
        
        # 初始化技能注册中心
        if self.config.enable_skills:
            try:
                from skills import get_skill_registry
                from skills.builtin import register_all_builtin_skills
                
                self._skill_registry = get_skill_registry()
                await register_all_builtin_skills()
                
                stats = await self._skill_registry.get_registry_stats()
                logger.info(
                    "Skill registry initialized with %d skills", 
                    stats.get("total_skills", 0)
                )
            except ImportError as e:
                logger.warning("Skill registry not available: %s", e)
        
        # 初始化 LangGraph
        if self.config.enable_langgraph:
            try:
                from agent.langgraph import LangGraphBuilder
                from agent.langgraph.checkpointer import create_simple_checkpointer
                
                checkpointer = create_simple_checkpointer()
                self._langgraph_builder = LangGraphBuilder(checkpointer=checkpointer)
                logger.info("LangGraph integration initialized")
            except ImportError as e:
                logger.warning("LangGraph not available: %s", e)
        
        self._components_initialized = True
        logger.info("MCP Server components initialized")

    async def register_skills_as_tools(self):
        """将技能注册为 MCP 工具"""
        if not self._skill_registry:
            logger.warning("Skill registry not available, skipping tool registration")
            return
        
        try:
            skills = await self._skill_registry.list_skills()
            
            for metadata in skills:
                tool_params = [
                    ToolParameter(
                        name=p.name,
                        type=p.type,
                        description=p.description,
                        required=p.required,
                        default=p.default,
                        enum=p.enum
                    )
                    for p in metadata.input_schema
                ]
                
                skill_id = metadata.skill_id
                
                # 创建闭包捕获 skill_id
                def make_handler(sid, registry):
                    async def handler(**kwargs):
                        return await registry.execute(sid, kwargs)
                    return handler
                
                self.register_tool(
                    name=skill_id,
                    handler=make_handler(skill_id, self._skill_registry),
                    description=metadata.description,
                    parameters=tool_params
                )
            
            logger.info("Registered %d skills as MCP tools", len(skills))
            
        except Exception as e:
            logger.error("Failed to register skills as tools: %s", e)

    def register_agent_tools(self):
        """注册智能体工具"""
        # 智能体对话工具
        self.register_tool(
            name="agent_chat",
            handler=self._agent_chat_tool_handler,
            description="与智能体进行对话",
            parameters=[
                ToolParameter(name="message", type="string", description="用户消息"),
                ToolParameter(
                    name="context",
                    type="object",
                    description="上下文信息",
                    required=False
                ),
            ]
        )
        
        # 智能体任务工具
        self.register_tool(
            name="agent_task",
            handler=self._agent_task_tool_handler,
            description="让智能体执行任务",
            parameters=[
                ToolParameter(name="task", type="string", description="任务描述"),
                ToolParameter(
                    name="tools",
                    type="array",
                    description="可用工具列表",
                    required=False
                ),
            ]
        )
        
        # DAG 执行工具
        self.register_tool(
            name="execute_dag",
            handler=self._execute_dag_tool_handler,
            description="执行DAG流程",
            parameters=[
                ToolParameter(name="dag_id", type="string", description="DAG ID"),
                ToolParameter(
                    name="params",
                    type="object",
                    description="执行参数",
                    required=False
                ),
            ]
        )
        
        logger.info("Registered agent tools")

    async def _agent_chat_tool_handler(
        self, 
        message: str, 
        context: Optional[dict] = None
    ) -> dict:
        """智能体对话工具处理器"""
        try:
            from agent.core import AgentCore, AgentConfig
            
            config = AgentConfig(max_iterations=self.config.max_iterations // 2)
            agent = AgentCore(config=config)
            result = await agent.run(message, context=context)
            return result
        except ImportError:
            return {
                "success": False,
                "error": "Agent module not available"
            }

    async def _agent_task_tool_handler(
        self, 
        task: str, 
        tools: Optional[list] = None
    ) -> dict:
        """智能体任务工具处理器"""
        try:
            from agent.core import AgentCore, AgentConfig
            
            config = AgentConfig(max_iterations=self.config.max_iterations)
            agent = AgentCore(config=config)
            
            # 获取可用工具
            if self._skill_registry:
                available_skills = await self._skill_registry.list_skills()
                available_tools = [
                    {"name": m.skill_id, "description": m.description}
                    for m in available_skills
                ]
                
                # 设置工具执行器
                registry = self._skill_registry
                async def tool_executor(action: str, action_input: dict):
                    return await registry.execute(action, action_input)
                
                agent._tool_executor = tool_executor  # pylint: disable=protected-access
            else:
                available_tools = []
            
            result = await agent.run(task, tools=tools or available_tools)
            return result
            
        except ImportError as e:
            return {"success": False, "error": f"Module not loaded: {e}"}

    async def _execute_dag_tool_handler(
        self, 
        dag_id: str, 
        params: Optional[dict] = None
    ) -> dict:
        """DAG 执行工具处理器"""
        try:
            from agent.orchestrator import get_orchestrator
            
            orchestrator = get_orchestrator()
            execution = await orchestrator.execute_dag(dag_id, params or {})
            
            return {
                "execution_id": execution.execution_id,
                "status": execution.status.value,
                "execution_time": execution.execution_time,
                "context": execution.context
            }
        except ImportError:
            return {"success": False, "error": "Orchestrator not available"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def start(self):
        """启动服务器"""
        if self._is_running:
            logger.warning("Server is already running")
            return
        
        # 初始化组件
        await self.initialize()
        
        # 注册技能和工具
        if self.config.enable_skills:
            await self.register_skills_as_tools()
        
        if self.config.enable_agent:
            self.register_agent_tools()
        
        # 集成 LangGraph 处理器
        if self.config.enable_langgraph and self._langgraph_builder:
            try:
                from mcp.langgraph_handlers import extend_mcp_server
                extend_mcp_server(self)
                logger.info("LangGraph handlers registered")
            except ImportError as e:
                logger.warning("Could not enable LangGraph handlers: %s", e)
        
        self._is_running = True
        self._stop_event.clear()
        logger.info("MCP Server started")

    async def stop(self):
        """停止服务器"""
        if not self._is_running:
            return
        
        logger.info("Stopping MCP Server...")
        
        # 停止 HTTP 服务器
        if self._http_server:
            await self._http_server.stop()
            self._http_server = None
        
        # 停止上下文管理器
        if self._context_manager:
            try:
                await self._context_manager.stop()
            except Exception as e:
                logger.warning("Error stopping context manager: %s", e)
        
        self._is_running = False
        self._stop_event.set()
        logger.info("MCP Server stopped")
    
    def _setup_handlers(self):
        """设置方法处理器"""
        self._handlers = {
            "initialize": self._handle_initialize,
            "initialized": self._handle_initialized,
            "ping": self._handle_ping,
            "tools/list": self._handle_tools_list,
            "tools/call": self._handle_tools_call,
            "prompts/list": self._handle_prompts_list,
            "prompts/get": self._handle_prompts_get,
            "resources/list": self._handle_resources_list,
            "resources/read": self._handle_resources_read,
            # 扩展方法
            "agent/chat": self._handle_agent_chat,
            "agent/task": self._handle_agent_task,
            "skills/list": self._handle_skills_list,
            "skills/execute": self._handle_skills_execute,
        }
    
    # ========== 工具注册 ==========
    
    def register_tool(
        self,
        name: str,
        handler: Callable,
        description: str = "",
        parameters: Optional[list[ToolParameter]] = None
    ):
        """注册工具"""
        tool_def = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters or []
        )
        self._tools[name] = (tool_def, handler)
        logger.info("Registered tool: %s", name)
    
    def tool(
        self,
        name: str,
        description: str = "",
        parameters: Optional[list[ToolParameter]] = None
    ):
        """工具装饰器"""
        def decorator(func: Callable) -> Callable:
            self.register_tool(name, func, description, parameters)
            return func
        return decorator
    
    # ========== 提示词注册 ==========
    
    def register_prompt(
        self,
        name: str,
        handler: Optional[Callable] = None,
        description: str = "",
        arguments: Optional[list[dict]] = None,
        template: Optional[str] = None,
        file_path: Optional[str] = None,
        url: Optional[str] = None,
        persist: bool = False
    ):
        """
        注册提示词
        
        Args:
            name: 提示词名称
            handler: 处理函数 (可选)
            description: 描述
            arguments: 参数列表
            template: 模板字符串 (可选)
            file_path: 文件路径 (可选)
            url: URL地址 (可选)
            persist: 是否持久化
        """
        # 确定来源和内容
        source = PromptSource.STATIC
        content = None
        
        if url:
            source = PromptSource.URL
            content = url
        elif file_path:
            source = PromptSource.FILE
            # 转换为绝对路径以确保持久化后能找到文件
            # 如果是相对路径，默认相对于当前工作目录
            content = str(Path(file_path).resolve())
        elif template:
            source = PromptSource.STATIC
            content = template
            
        # 异步注册任务
        async def _do_register():
            await self._prompt_manager.register(
                name=name,
                description=description,
                arguments=arguments or [],
                content=content,
                source=source,
                persist=persist
            )

        # 执行注册
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.create_task(_do_register())
            else:
                loop.run_until_complete(_do_register())
        except RuntimeError:
            asyncio.run(_do_register())

        # 如果提供了处理器，注册到本地
        if handler:
            self._local_prompt_handlers[name] = handler
            
        logger.info("Registered prompt: %s (source=%s)", name, source.value)
    
    # ========== 资源注册 ==========
    
    def register_resource(
        self,
        uri: str,
        handler: Optional[Callable] = None,
        name: str = "",
        description: str = "",
        mime_type: str = "text/plain",
        file_path: Optional[str] = None,
        content: Optional[str] = None
    ):
        """
        注册资源
        
        Args:
            uri: 资源URI
            handler: 处理函数 (可选)
            name: 资源名称
            description: 描述
            mime_type: MIME类型
            file_path: 文件路径 (可选)
            content: 静态内容 (可选)
        """
        if handler is None:
            if file_path:
                path_obj = Path(file_path)
                def make_file_handler(p):
                    async def _handler():
                        if not p.exists():
                            raise ValueError(f"File not found: {p}")
                        return await asyncio.to_thread(p.read_text, encoding='utf-8')
                    return _handler
                handler = make_file_handler(path_obj)
            elif content is not None:
                handler = lambda: content
                
        if handler:
            self._resource_manager.register(
                uri=uri,
                handler=handler,
                name=name,
                description=description,
                mime_type=mime_type
            )
            logger.info("Registered resource: %s", uri)
        else:
            logger.warning("Register resource failed: no handler or content provided for %s", uri)
    
    # ========== 请求处理 ==========
    
    async def handle_request(self, request_data: dict) -> dict:
        """
        处理请求
        
        Args:
            request_data: 请求数据
        
        Returns:
            响应数据
        """
        try:
            request = MCPRequest(**request_data)
        except Exception as e:
            logger.error("Invalid request: %s", e)
            return MCPResponse.from_error(
                None,
                MCPErrorCode.PARSE_ERROR,
                f"Invalid request: {str(e)}"
            ).model_dump()
        
        # 查找处理器
        handler = self._handlers.get(request.method)
        if handler is None:
            logger.warning("Method not found: %s", request.method)
            return MCPResponse.from_error(
                request.id,
                MCPErrorCode.METHOD_NOT_FOUND,
                f"Method not found: {request.method}"
            ).model_dump()
        
        # 执行处理器
        try:
            result = await handler(request.params or {})
            return MCPResponse.success(request.id, result).model_dump()
        except Exception as e:
            logger.error("Handler error for %s: %s", request.method, e)
            return MCPResponse.from_error(
                request.id,
                MCPErrorCode.INTERNAL_ERROR,
                str(e)
            ).model_dump()
    
    # ========== 标准处理器 ==========
    
    async def _handle_initialize(self, params: dict) -> dict:  # pylint: disable=unused-argument
        """处理初始化"""
        self._initialized = True
        return {
            "protocolVersion": "2024-11-05",
            "serverInfo": self.server_info.to_dict(),
            "capabilities": self.capabilities.to_dict()
        }
    
    async def _handle_initialized(self, params: dict) -> None:  # pylint: disable=unused-argument
        """处理初始化完成通知"""
        logger.info("Client initialized")
        return None
    
    async def _handle_ping(self, params: dict) -> dict:  # pylint: disable=unused-argument
        """处理心跳"""
        return {"status": "ok"}
    
    async def _handle_tools_list(self, params: dict) -> dict:  # pylint: disable=unused-argument
        """列出工具"""
        tools = [
            tool_def.to_mcp_format()
            for tool_def, _ in self._tools.values()
        ]
        return {"tools": tools}
    
    async def _handle_tools_call(self, params: dict) -> dict:
        """调用工具"""
        name = params.get("name")
        arguments = params.get("arguments", {})
        
        if name not in self._tools:
            raise ValueError(f"Tool not found: {name}")
        
        _, handler = self._tools[name]
        
        # 执行工具
        if asyncio.iscoroutinefunction(handler):
            result = await handler(**arguments)
        else:
            result = handler(**arguments)
        
        # 格式化结果
        if isinstance(result, dict):
            content = json.dumps(result, ensure_ascii=False, indent=2)
        else:
            content = str(result)
        
        return {
            "content": [
                {"type": "text", "text": content}
            ]
        }
    
    async def _handle_prompts_list(self, params: dict) -> dict:  # pylint: disable=unused-argument
        """列出提示词"""
        prompts = []
        for meta in self._prompt_manager.list_prompts():
            from .protocol import PromptArgument
            args = [PromptArgument(**arg) for arg in meta.arguments]
            
            prompts.append(PromptDefinition(
                name=meta.name,
                description=meta.description,
                arguments=args
            ).to_mcp_format())
            
        return {"prompts": prompts}
    
    async def _handle_prompts_get(self, params: dict) -> dict:
        """获取提示词"""
        name = params.get("name")
        arguments = params.get("arguments", {})
        
        result = ""
        
        # 1. 优先尝试本地处理器
        if name in self._local_prompt_handlers:
            handler = self._local_prompt_handlers[name]
            if asyncio.iscoroutinefunction(handler):
                result = await handler(**arguments)
            else:
                result = handler(**arguments)
        else:
            # 2. 尝试从管理器获取内容并格式化
            try:
                template = await self._prompt_manager.get_content(name)
                # 使用 format 进行简单的模板替换
                # TODO: 支持更复杂的模板引擎如 Jinja2
                result = template.format(**arguments)
            except Exception as e:
                raise ValueError(f"Failed to get prompt '{name}': {e}") from e
        
        return {
            "messages": [
                {"role": "user", "content": {"type": "text", "text": result}}
            ]
        }
    
    async def _handle_resources_list(self, params: dict) -> dict:  # pylint: disable=unused-argument
        """列出资源"""
        resources = [
            r.to_mcp_format() 
            for r in self._resource_manager.list_resources()
        ]
        return {"resources": resources}
    
    async def _handle_resources_read(self, params: dict) -> dict:
        """读取资源"""
        uri = params.get("uri")
        
        handler = self._resource_manager.get_handler(uri)
        resource_def = self._resource_manager.get_definition(uri)
        
        if not handler or not resource_def:
            raise ValueError(f"Resource not found: {uri}")
        
        if asyncio.iscoroutinefunction(handler):
            content = await handler()
        else:
            content = handler()
        
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": resource_def.mime_type,
                    "text": content
                }
            ]
        }
    
    # ========== 扩展处理器 ==========
    
    async def _handle_agent_chat(self, params: dict) -> dict:
        """智能体对话"""
        message = params.get("message", "")
        context = params.get("context", {})

        try:
            from agent.core import AgentCore, AgentConfig

            config = AgentConfig(max_iterations=5)
            agent = AgentCore(config=config)
            result = await agent.run(message, context=context)

            return {
                "success": result.get("success", False),
                "response": result.get("output", ""),
                "metrics": result.get("metrics", {})
            }
        except ImportError:
            return {
                "success": False,
                "response": f"[Agent未配置] 收到消息: {message}",
                "note": "需要配置智能体核心"
            }
        except Exception as e:  # pylint: disable=broad-exception-caught
            return {"success": False, "error": str(e)}

    async def _handle_agent_task(self, params: dict) -> dict:
        """智能体任务"""
        task = params.get("task", "")
        tools = params.get("tools")

        try:
            from agent.core import AgentCore, AgentConfig
            from skills import get_skill_registry

            config = AgentConfig(max_iterations=10)
            agent = AgentCore(config=config)

            # 获取可用工具
            registry = get_skill_registry()
            available_skills = await registry.list_skills()
            available_tools = [
                {"name": m.skill_id, "description": m.description}
                for m in available_skills
            ]

            # 设置工具执行器
            async def tool_executor(action: str, action_input: dict):
                return await registry.execute(action, action_input)

            agent._tool_executor = tool_executor  # pylint: disable=protected-access

            result = await agent.run(task, tools=tools or available_tools)
            return result
        except ImportError as e:
            return {"success": False, "error": f"Module not loaded: {e}"}
        except Exception as e:  # pylint: disable=broad-exception-caught
            return {"success": False, "error": str(e)}

    async def _handle_skills_list(self, params: dict) -> dict:  # pylint: disable=unused-argument
        """列出技能"""
        try:
            from skills import get_skill_registry
            registry = get_skill_registry()
            skills = await registry.list_skills()
            return {
                "skills": [s.to_dict() for s in skills],
                "count": len(skills)
            }
        except ImportError:
            return {"skills": [], "count": 0, "note": "Skills module not loaded"}
        except Exception as e:  # pylint: disable=broad-exception-caught
            return {"skills": [], "count": 0, "error": str(e)}

    async def _handle_skills_execute(self, params: dict) -> dict:
        """执行技能"""
        skill_id = params.get("skill_id")
        skill_params = params.get("params", {})

        try:
            from skills import get_skill_registry
            registry = get_skill_registry()
            result = await registry.execute(skill_id, skill_params)

            if hasattr(result, 'to_dict'):
                return {"success": True, "result": result.to_dict()}
            return {"success": True, "result": result}
        except ImportError:
            return {"success": False, "error": "Skills module not loaded"}
        except Exception as e:  # pylint: disable=broad-exception-caught
            return {"success": False, "error": str(e)}
    
    # ========== 运行模式 ==========
    
    async def run_stdio(self):
        """通过标准输入/输出运行（MCP 模式）"""
        await self.start()
        
        logger.info("Starting MCP server on stdio")
        
        reader = asyncio.StreamReader()
        protocol = asyncio.StreamReaderProtocol(reader)
        await asyncio.get_event_loop().connect_read_pipe(
            lambda: protocol, sys.stdin
        )
        
        writer_transport, writer_protocol = await asyncio.get_event_loop().connect_write_pipe(
            asyncio.streams.FlowControlMixin, sys.stdout
        )
        writer = asyncio.StreamWriter(
            writer_transport, writer_protocol, reader, asyncio.get_event_loop()
        )
        
        while not self._stop_event.is_set():
            try:
                line = await reader.readline()
                if not line:
                    break
                
                request_data = json.loads(line.decode())
                response_data = await self.handle_request(request_data)
                
                response_line = json.dumps(response_data) + "\n"
                writer.write(response_line.encode())
                await writer.drain()
                
            except json.JSONDecodeError as e:
                logger.error("JSON decode error: %s", e)
            except Exception as e:
                logger.error("Error processing request: %s", e)
        
        await self.stop()

    async def run_http(self):
        """运行 HTTP 服务器模式"""
        await self.start()
        
        try:
            from .gateway import Gateway
            from .http_server import create_http_server
            
            # 创建网关
            self._gateway = Gateway()
            
            # 创建 HTTP 服务器
            self._http_server = await create_http_server(
                host=self.config.host,
                port=self.config.port,
                mcp_server=self,
                gateway=self._gateway,
                enable_auth=self.config.enable_auth,
                enable_rate_limit=self.config.enable_rate_limit,
                api_key=self.config.api_key,
                full_mode=False
            )
            
            logger.info(
                "Starting HTTP server on %s:%d", 
                self.config.host, 
                self.config.port
            )
            await self._http_server.start()
            
            # 设置信号处理
            self._setup_signal_handlers()
            
            # 等待停止信号
            await self._stop_event.wait()
            
        except ImportError as e:
            logger.error("HTTP server dependencies not available: %s", e)
            raise
        finally:
            await self.stop()

    async def run_agent(self):
        """运行智能体交互模式"""
        await self.start()
        
        try:
            from agent.core import AgentCore, AgentConfig
            from agent.memory import get_memory_system
            
            # 初始化记忆系统
            memory = get_memory_system()
            
            # 创建智能体
            agent_config = AgentConfig(
                name="交互式智能体",
                enable_memory=True,
                max_iterations=self.config.max_iterations
            )
            
            agent = AgentCore(config=agent_config, memory=memory)
            
            # 设置工具执行器
            if self._skill_registry:
                registry = self._skill_registry
                async def tool_executor(action: str, action_input: dict):
                    return await registry.execute(action, action_input)
                agent._tool_executor = tool_executor  # pylint: disable=protected-access
            
            logger.info("Agent ready. Type your message (or 'quit' to exit):")
            
            # 交互循环
            while not self._stop_event.is_set():
                try:
                    user_input = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: input("\n> ").strip()
                    )
                    
                    if user_input.lower() in ("quit", "exit", "q"):
                        break
                    
                    if not user_input:
                        continue
                    
                    result = await agent.run(user_input)
                    
                    print("\n" + "=" * 50)
                    if result.get("success"):
                        print(f"输出: {result.get('output')}")
                    else:
                        print(f"错误: {result.get('error')}")
                    
                    print(f"\n步骤数: {result.get('metrics', {}).get('total_steps', 0)}")
                    print(f"耗时: {result.get('metrics', {}).get('execution_time', 0):.2f}s")
                    print("=" * 50)
                    
                except KeyboardInterrupt:
                    break
                except EOFError:
                    break
            
            logger.info("Agent stopped")
            
        except ImportError as e:
            logger.error("Agent dependencies not available: %s", e)
            raise
        finally:
            await self.stop()

    async def run_full(self):
        """运行完整模式（MCP + HTTP + Agent）"""
        await self.start()
        
        try:
            from .gateway import Gateway
            from .http_server import create_http_server
            
            # 创建网关
            self._gateway = Gateway()
            
            # 创建完整模式 HTTP 服务器
            self._http_server = await create_http_server(
                host=self.config.host,
                port=self.config.port,
                mcp_server=self,
                gateway=self._gateway,
                enable_auth=self.config.enable_auth,
                enable_rate_limit=self.config.enable_rate_limit,
                api_key=self.config.api_key,
                full_mode=True  # 启用完整模式
            )
            
            logger.info(
                "Starting full server on %s:%d", 
                self.config.host, 
                self.config.port
            )
            await self._http_server.start()
            
            # 设置信号处理
            self._setup_signal_handlers()
            
            logger.info("Full server ready. Press Ctrl+C to stop.")
            
            # 等待停止信号
            await self._stop_event.wait()
            
        except ImportError as e:
            logger.error("Full server dependencies not available: %s", e)
            raise
        finally:
            await self.stop()

    async def run(self, mode: Optional[str] = None):
        """
        根据模式运行服务器
        
        Args:
            mode: 运行模式 (mcp, http, agent, full)，默认使用配置中的模式
        """
        run_mode = mode or self.config.mode
        
        logger.info("Starting MCP Server in %s mode", run_mode)
        
        if run_mode == "mcp":
            await self.run_stdio()
        elif run_mode == "http":
            await self.run_http()
        elif run_mode == "agent":
            await self.run_agent()
        elif run_mode == "full":
            await self.run_full()
        else:
            raise ValueError(f"Unknown mode: {run_mode}")

    def _setup_signal_handlers(self):
        """设置信号处理器"""
        def signal_handler():
            logger.info("Received shutdown signal")
            self._stop_event.set()
        
        try:
            loop = asyncio.get_event_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, signal_handler)
        except (NotImplementedError, RuntimeError):
            # Windows 或其他不支持的平台
            logger.warning("Signal handlers not supported on this platform")


def create_server(
    name: str = "mcp-agent-server",
    version: str = "1.0.0",
    register_builtin_skills: bool = True
) -> MCPServer:
    """
    创建 MCP 服务器
    
    Args:
        name: 服务器名称
        version: 服务器版本
        register_builtin_skills: 是否注册内置技能
    
    Returns:
        MCP 服务器实例
    """
    server = MCPServer(name=name, version=version)
    
    # 注册内置技能作为工具
    if register_builtin_skills:
        _register_skill_tools(server)
    
    return server


async def _register_skill_tools_async(server: MCPServer):
    """将技能注册为工具（异步版本）"""
    try:
        from skills.builtin import register_all_builtin_skills
        from skills import get_skill_registry

        # 注册内置技能
        await register_all_builtin_skills()

        # 将技能转换为工具
        registry = get_skill_registry()
        skills = await registry.list_skills()

        for metadata in skills:
            tool_params = [
                ToolParameter(
                    name=p.name,
                    type=p.type,
                    description=p.description,
                    required=p.required,
                    default=p.default,
                    enum=p.enum
                )
                for p in metadata.input_schema
            ]

            # 创建工具处理器闭包
            skill_id = metadata.skill_id

            def make_handler(sid):
                async def handler(**kwargs):
                    return await registry.execute(sid, kwargs)
                return handler

            server.register_tool(
                name=skill_id,
                handler=make_handler(skill_id),
                description=metadata.description,
                parameters=tool_params
            )

        stats = await registry.get_registry_stats()
        logger.info("Registered %d skills as tools", stats.get("total_skills", 0))

    except ImportError as e:
        logger.warning("Could not register skill tools: %s", e)


def _register_skill_tools(server: MCPServer):
    """将技能注册为工具（同步包装）"""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # 如果事件循环正在运行，创建任务
            asyncio.ensure_future(_register_skill_tools_async(server))
        else:
            loop.run_until_complete(_register_skill_tools_async(server))
    except RuntimeError:
        # 没有事件循环，创建新的
        asyncio.run(_register_skill_tools_async(server))


async def run_server(
    name: str = "mcp-agent-server",
    version: str = "1.0.0"
):
    """运行 MCP 服务器（简单模式）"""
    server = create_server(name, version)
    await server.run_stdio()


async def run_server_with_config(config: ServerConfig):
    """
    使用配置运行服务器
    
    Args:
        config: 服务器配置
    """
    server = MCPServer(
        name=config.name,
        version=config.version,
        config=config
    )
    
    await server.run(config.mode)


async def main_async(args: Optional[argparse.Namespace] = None):
    """
    异步主函数
    
    Args:
        args: 命令行参数（None 则从命令行解析）
    """
    # 解析参数
    if args is None:
        args = parse_args()
    
    # 设置日志
    setup_logging(args.log_level, args.debug)
    
    # 创建配置
    config = ServerConfig.from_args(args)
    
    logger.info("Starting MCP Agent Server (mode=%s)", config.mode)
    logger.info("Config: %s", config.to_dict())
    
    # 运行服务器
    await run_server_with_config(config)


def main(args: Optional[list] = None):
    """
    主入口函数
    
    可以从命令行调用，也可以被其他模块调用
    
    Args:
        args: 命令行参数列表（None 则使用 sys.argv）
    
    示例:
        # 命令行调用
        python -m mcp.server --mode http --port 8080
        
        # 代码调用
        from mcp.server import main
        main(["--mode", "full", "--port", "9000"])
    """
    parsed_args = parse_args(args)
    asyncio.run(main_async(parsed_args))
