# MCP Agent Server

一个集成多种AI Agent SDK的MCP（Model Context Protocol）服务器，支持通过标准化协议暴露AI能力和工具，并提供**生产级Agent Skills服务**。

## 功能特性

- 🔌 **MCP协议支持**: 完整实现MCP协议，支持stdio模式通信
- 🤖 **多Agent支持**: 同时支持OpenAI、Anthropic和**Kimi Agent SDK**
- 🌙 **Kimi集成**: 完整支持[Kimi Agent SDK](https://github.com/MoonshotAI/kimi-agent-sdk)
- 🛠️ **可扩展工具系统**: 装饰器风格的工具注册，轻松扩展
- 📝 **提示词模板**: 内置提示词模板管理
- 🔧 **类型安全**: 使用Pydantic进行数据验证

### 生产级特性

- ⚡ **技能执行引擎**: 幂等性控制、超时管理、智能重试、熔断降级
- 🔒 **安全网关**: JWT/API Key认证、多级限流、请求验证
- 📊 **监控审计**: Prometheus指标、分布式链路追踪、审计日志
- 🏃 **运行时管理**: 资源监控、健康检查、动态配置
- 🌐 **HTTP服务**: RESTful API、批量执行、异步任务

## 项目结构

```
mcp/
├── src/
│   └── mcp_agent_server/
│       ├── __init__.py          # 包入口
│       ├── server.py            # MCP服务器主模块（生产级）
│       ├── agent_client.py      # Agent SDK客户端
│       ├── tools.py             # 工具注册和管理
│       ├── config.py            # 配置管理
│       │
│       │   # 生产级核心模块
│       ├── models.py            # 标准化请求/响应模型
│       ├── executor.py          # 技能执行引擎
│       ├── runtime.py           # 运行时管理器
│       ├── http_server.py       # HTTP服务接入层
│       ├── skill_registry.py    # 技能注册中心
│       ├── context.py           # 上下文管理
│       ├── orchestrator.py      # 编排引擎
│       ├── gateway.py           # 网关（鉴权、限流）
│       ├── monitoring.py        # 监控与审计
│       │
│       │   # 原子技能库
│       └── skills/
│           ├── __init__.py      # 技能初始化
│           ├── text_skills.py   # 文本处理技能
│           ├── data_skills.py   # 数据处理技能
│           ├── file_skills.py   # 文件处理技能
│           ├── utility_skills.py # 工具类技能
│           ├── api_skills.py    # API调用技能
│           └── database_skills.py # 数据库技能
├── examples/
│   └── custom_tools.py          # 自定义工具示例
├── tests/
│   ├── test_server.py           # 服务器测试
│   └── test_tools.py            # 工具测试
├── pyproject.toml               # 项目配置
├── requirements.txt             # 依赖列表
└── README.md                    # 本文档
```

## 快速开始

### 1. 安装依赖

```bash
# 使用pip
pip install -r requirements.txt

# 或使用pip安装项目
pip install -e .
```

### 2. 配置环境变量

创建 `.env` 文件：

```bash
# OpenAI API配置
OPENAI_API_KEY=your-openai-api-key-here

# Anthropic API配置（可选）
ANTHROPIC_API_KEY=your-anthropic-api-key-here

# 服务器配置
LOG_LEVEL=INFO
```

### 3. 运行服务器

```bash
# 直接运行MCP stdio模式（默认启用所有生产级特性）
python -m mcp_agent_server.server

# 或使用安装的命令
mcp-agent-server

# 启用调试日志
mcp-agent-server --debug

# 启用认证
mcp-agent-server --auth

# 禁用限流
mcp-agent-server --no-rate-limit

# 禁用监控
mcp-agent-server --no-monitoring

# 禁用技能系统
mcp-agent-server --no-skills

# 启动HTTP服务器模式（REST API）
mcp-agent-server --http --host 0.0.0.0 --port 8080
```

## Agent Skills 服务

Agent Skills是生产级的原子化、可复用、可执行任务单元，通过MCP协议和HTTP API进行服务通讯调用。

### 内置技能列表

#### 文本处理技能

| 技能ID | 名称 | 描述 |
|--------|------|------|
| `text_summary` | 文本摘要 | 对长文本进行智能摘要 |
| `text_translate` | 文本翻译 | 中英文互译 |
| `text_extract_keywords` | 关键词提取 | 从文本提取关键词 |
| `text_sentiment` | 情感分析 | 分析文本情感倾向 |

#### API调用技能

| 技能ID | 名称 | 描述 |
|--------|------|------|
| `http_request` | HTTP请求 | 发送GET/POST/PUT/DELETE请求 |
| `webhook_call` | Webhook调用 | 调用Webhook接口 |
| `weather_query` | 天气查询 | 查询城市天气 |
| `express_query` | 快递查询 | 查询物流信息 |
| `exchange_rate` | 汇率查询 | 货币汇率转换 |
| `ip_lookup` | IP查询 | 查询IP地理位置 |

#### 数据库技能

| 技能ID | 名称 | 描述 |
|--------|------|------|
| `sql_query` | SQL查询 | 执行SELECT查询（防注入） |
| `redis_get` | Redis读取 | 读取Redis数据 |
| `es_search` | ES搜索 | Elasticsearch全文搜索 |
| `data_export` | 数据导出 | 导出JSON/CSV格式 |

#### 工具类技能

| 技能ID | 名称 | 描述 |
|--------|------|------|
| `calculator` | 计算器 | 数学表达式计算 |
| `datetime` | 日期时间 | 时间格式转换 |
| `hash` | 哈希计算 | MD5/SHA256哈希 |
| `uuid` | UUID生成 | 生成UUID |
| `json_format` | JSON格式化 | JSON美化/压缩 |

### 通过MCP调用技能

```json
// 请求
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "skills/execute",
  "params": {
    "skill_id": "text_summary",
    "task_id": "task-001",
    "tenant_id": "public",
    "input": {
      "text": "这是一段需要摘要的长文本...",
      "max_length": 200,
      "style": "concise"
    },
    "control": {
      "timeout": 30,
      "retry_times": 2
    }
  }
}

// 响应
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "skill_id": "text_summary",
    "task_id": "task-001",
    "tenant_id": "public",
    "request_id": "req-xxx",
    "status": "success",
    "result": {
      "summary": "摘要内容...",
      "original_length": 1000,
      "summary_length": 200
    },
    "metrics": {
      "execute_time": 0.5,
      "start_time": "2026-01-29 10:00:00",
      "end_time": "2026-01-29 10:00:00"
    }
  }
}
```

### 通过HTTP API调用技能

启动HTTP服务器后，可通过REST API调用：

```bash
# 执行技能
curl -X POST http://localhost:8080/api/v1/skills/execute \
  -H "Content-Type: application/json" \
  -d '{
    "skill_id": "text_summary",
    "task_id": "task-001",
    "params": {
      "text": "需要摘要的文本...",
      "max_length": 200
    }
  }'

# 列出所有技能
curl http://localhost:8080/api/v1/skills

# 健康检查
curl http://localhost:8080/api/v1/health

# 获取指标
curl http://localhost:8080/api/v1/metrics
```

### 开发自定义技能

使用装饰器注册自定义技能：

```python
from mcp_agent_server.skill_registry import (
    skill, SkillParameter, SkillCategory, get_skill_registry
)

@skill(
    skill_id="my_custom_skill",
    name="我的自定义技能",
    description="执行自定义业务逻辑",
    parameters=[
        SkillParameter(
            name="input_text",
            type="string",
            description="输入文本",
            min_length=1,
            max_length=10000
        ),
        SkillParameter(
            name="option",
            type="string",
            description="处理选项",
            required=False,
            default="default",
            enum=["default", "advanced"]
        )
    ],
    category=SkillCategory.CUSTOM,
    timeout=30.0,
    tags=["custom", "example"]
)
async def my_custom_skill(input_text: str, option: str = "default") -> dict:
    """
    自定义技能实现
    
    遵循生产级规范：
    - 单一职责：一个技能只做一件事
    - 无状态：不存储上下文数据
    - 幂等性：支持重复调用
    - 标准化出参：返回dict格式
    """
    # 业务逻辑
    result = process_text(input_text, option)
    
    return {
        "processed_text": result,
        "option_used": option
    }

# 注册技能
async def register_custom_skills():
    registry = get_skill_registry()
    await registry.register(
        my_custom_skill._skill_metadata,
        my_custom_skill
    )
```

### 标准化错误码

| 错误码 | 说明 | MCP处理策略 |
|--------|------|-------------|
| `PARAM_ERROR` | 参数错误 | 不重试 |
| `RES_ERROR` | 资源错误 | 按需重试 |
| `TIMEOUT` | 执行超时 | 重试或熔断 |
| `BIZ_ERROR` | 业务错误 | 不重试 |
| `SYS_ERROR` | 系统错误 | 可重试 |
| `LIMIT_ERROR` | 限流错误 | 延迟重试 |

### 4. 在Cursor/Claude中配置

在 `~/.cursor/mcp.json` 或相应配置文件中添加：

```json
{
  "mcpServers": {
    "agent-server": {
      "command": "python",
      "args": ["-m", "mcp_agent_server.server"],
      "cwd": "/path/to/mcp"
    }
  }
}
```

## 内置工具

### Agent工具 (OpenAI/Anthropic)

| 工具名 | 描述 |
|--------|------|
| `agent_chat` | 与AI Agent进行对话 |
| `agent_analyze` | 使用AI分析文本（摘要/情感/要点/翻译） |
| `agent_code_review` | AI代码审查 |

### Kimi Agent工具

基于[Kimi Agent SDK](https://github.com/MoonshotAI/kimi-agent-sdk)的工具：

| 工具名 | 描述 |
|--------|------|
| `kimi_chat` | 使用Kimi Agent进行智能对话 |
| `kimi_code_task` | 使用Kimi执行代码任务（分析、生成、重构） |
| `kimi_run_agent` | 运行Kimi Agent执行复杂任务，支持多轮交互 |
| `kimi_file_analysis` | 使用Kimi分析文件内容 |
| `kimi_search_and_answer` | 使用Kimi搜索信息并回答问题 |

### 实用工具

| 工具名 | 描述 |
|--------|------|
| `echo` | 回显消息（测试用） |
| `get_current_time` | 获取当前时间 |

## 扩展工具

使用装饰器轻松添加自定义工具：

```python
from mcp_agent_server.tools import tool_registry, ToolParameter

@tool_registry.register(
    name="my_tool",
    description="我的自定义工具",
    parameters=[
        ToolParameter(name="input", type="string", description="输入参数"),
        ToolParameter(name="count", type="integer", description="数量", required=False),
    ],
    category="custom"
)
async def my_tool(input: str, count: int = 1) -> str:
    """实现你的工具逻辑"""
    return f"处理了 {input}，次数: {count}"
```

### 参数类型

支持的参数类型：
- `string` - 字符串
- `integer` - 整数
- `number` - 浮点数
- `boolean` - 布尔值
- `array` - 数组
- `object` - 对象

### 类型自动推断

如果不指定参数，工具注册器会自动从函数签名推断：

```python
@tool_registry.register(name="auto_infer")
async def auto_infer(name: str, count: int = 10, enabled: bool = True):
    """参数会自动推断类型"""
    pass
```

## Agent客户端使用

独立使用Agent客户端：

```python
from mcp_agent_server.agent_client import AgentClient, AgentMessage

# 创建客户端（自动选择可用的提供商）
client = AgentClient()

# 或指定提供商
client = AgentClient(provider="openai")

# 简单对话
messages = [
    AgentMessage(role="system", content="你是一个有帮助的助手"),
    AgentMessage(role="user", content="你好！")
]
response = await client.chat(messages)
print(response.content)

# 使用工具
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "获取天气",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"}
            },
            "required": ["city"]
        }
    }
}]
response = await client.chat(messages, tools=tools)
```

## MCP协议支持

### 已实现的方法

- `initialize` - 初始化连接
- `initialized` - 初始化完成通知
- `tools/list` - 列出可用工具
- `tools/call` - 调用工具
- `resources/list` - 列出资源
- `resources/read` - 读取资源
- `prompts/list` - 列出提示词模板
- `prompts/get` - 获取提示词
- `ping` - 心跳检测

## IDE 安装配置教程

### Cursor IDE

Cursor 原生支持 MCP 协议，配置非常简单。

#### 方法一：使用 Cursor 设置界面

1. 打开 Cursor IDE
2. 进入 **Settings** → **Features** → **MCP Servers**
3. 点击 **Add New MCP Server**
4. 填写配置：
   - **Name**: `agent-server`
   - **Command**: `python`
   - **Args**: `-m mcp_agent_server.server`
   - **Working Directory**: `/path/to/mcp`（项目路径）

#### 方法二：手动编辑配置文件

编辑配置文件 `~/.cursor/mcp.json`：

**macOS/Linux:**
```bash
mkdir -p ~/.cursor
nano ~/.cursor/mcp.json
```

**Windows:**
```powershell
mkdir -Force "$env:USERPROFILE\.cursor"
notepad "$env:USERPROFILE\.cursor\mcp.json"
```

添加以下配置：

```json
{
  "mcpServers": {
    "agent-server": {
      "command": "python",
      "args": ["-m", "mcp_agent_server.server"],
      "cwd": "/path/to/mcp",
      "env": {
        "OPENAI_API_KEY": "your-api-key",
        "LOG_LEVEL": "INFO"
      }
    }
  }
}
```

#### 方法三：使用 uv 运行（推荐）

如果使用 [uv](https://github.com/astral-sh/uv) 作为包管理器：

```json
{
  "mcpServers": {
    "agent-server": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/mcp", "python", "-m", "mcp_agent_server.server"]
    }
  }
}
```

#### 验证安装

1. 重启 Cursor IDE
2. 在聊天窗口中，MCP 工具会自动加载
3. 输入 `@` 查看可用的 MCP 工具
4. 或者让 AI 调用工具，例如：`"使用 echo 工具回显 Hello World"`

---

### VS Code + Continue 扩展

[Continue](https://continue.dev/) 是 VS Code 的 AI 编程助手扩展，支持 MCP 协议。

#### 1. 安装 Continue 扩展

```bash
# 在 VS Code 扩展市场搜索 "Continue" 并安装
# 或使用命令行
code --install-extension Continue.continue
```

#### 2. 配置 MCP Server

编辑 Continue 配置文件 `~/.continue/config.json`：

```json
{
  "models": [...],
  "mcpServers": [
    {
      "name": "agent-server",
      "command": "python",
      "args": ["-m", "mcp_agent_server.server"],
      "cwd": "/path/to/mcp",
      "env": {
        "OPENAI_API_KEY": "your-api-key"
      }
    }
  ]
}
```

#### 3. 重启 VS Code

重启 VS Code 后，Continue 会自动连接 MCP Server。

---

### Claude Desktop

Claude Desktop 原生支持 MCP，配置方式如下：

#### macOS

编辑 `~/Library/Application Support/Claude/claude_desktop_config.json`：

```bash
mkdir -p ~/Library/Application\ Support/Claude
nano ~/Library/Application\ Support/Claude/claude_desktop_config.json
```

#### Windows

编辑 `%APPDATA%\Claude\claude_desktop_config.json`：

```powershell
mkdir -Force "$env:APPDATA\Claude"
notepad "$env:APPDATA\Claude\claude_desktop_config.json"
```

#### 配置内容

```json
{
  "mcpServers": {
    "agent-server": {
      "command": "python",
      "args": ["-m", "mcp_agent_server.server"],
      "cwd": "/path/to/mcp",
      "env": {
        "OPENAI_API_KEY": "your-api-key",
        "ANTHROPIC_API_KEY": "your-anthropic-key"
      }
    }
  }
}
```

重启 Claude Desktop 后，可以在对话中使用 MCP 工具。

---

### Windsurf IDE

Windsurf (Codeium) 也支持 MCP 协议：

#### 配置文件位置

- **macOS**: `~/.codeium/windsurf/mcp_config.json`
- **Windows**: `%USERPROFILE%\.codeium\windsurf\mcp_config.json`
- **Linux**: `~/.codeium/windsurf/mcp_config.json`

#### 配置内容

```json
{
  "mcpServers": {
    "agent-server": {
      "command": "python",
      "args": ["-m", "mcp_agent_server.server"],
      "cwd": "/path/to/mcp"
    }
  }
}
```

---

### Zed 编辑器

Zed 通过 Assistant 面板支持 MCP：

编辑 `~/.config/zed/settings.json`：

```json
{
  "assistant": {
    "version": "2",
    "mcp_servers": {
      "agent-server": {
        "command": "python",
        "args": ["-m", "mcp_agent_server.server"],
        "cwd": "/path/to/mcp"
      }
    }
  }
}
```

---

### 通用配置说明

#### 环境变量配置

在 MCP 配置中，可以通过 `env` 字段设置环境变量：

```json
{
  "mcpServers": {
    "agent-server": {
      "command": "python",
      "args": ["-m", "mcp_agent_server.server"],
      "cwd": "/path/to/mcp",
      "env": {
        "OPENAI_API_KEY": "sk-xxx",
        "ANTHROPIC_API_KEY": "sk-ant-xxx",
        "KIMI_CLI_PATH": "/usr/local/bin/kimi",
        "LOG_LEVEL": "DEBUG"
      }
    }
  }
}
```

#### 使用 .env 文件

也可以在项目目录创建 `.env` 文件，服务器会自动加载：

```bash
# /path/to/mcp/.env
OPENAI_API_KEY=sk-xxx
ANTHROPIC_API_KEY=sk-ant-xxx
LOG_LEVEL=INFO
```

#### 使用 pipx 全局安装

```bash
# 全局安装
pipx install /path/to/mcp

# 配置中使用
{
  "mcpServers": {
    "agent-server": {
      "command": "mcp-agent-server"
    }
  }
}
```

#### 故障排查

**问题：MCP Server 无法启动**

1. 确保 Python 环境正确：
   ```bash
   python -c "import mcp_agent_server; print('OK')"
   ```

2. 检查日志输出：
   ```bash
   LOG_LEVEL=DEBUG python -m mcp_agent_server.server
   ```

3. 验证配置文件语法：
   ```bash
   python -c "import json; json.load(open('~/.cursor/mcp.json'))"
   ```

**问题：工具不显示**

1. 确保服务器配置正确
2. 重启 IDE
3. 检查 IDE 的 MCP 日志/输出面板

**问题：API 调用失败**

1. 检查 API Key 是否正确设置
2. 确认网络连接正常
3. 查看服务器日志了解详细错误

---

## 运行测试

```bash
# 安装测试依赖
pip install pytest pytest-asyncio

# 运行测试
pytest tests/ -v
```

## 配置选项

完整的环境变量示例请参考 [docs/env-example.md](docs/env-example.md)。

### 服务器配置

| 环境变量 | 描述 | 默认值 |
|----------|------|--------|
| `MCP_SERVER_HOST` | 服务器主机 | localhost |
| `MCP_SERVER_PORT` | 服务器端口 | 8080 |
| `LOG_LEVEL` | 日志级别 | INFO |
| `DEBUG` | 调试模式 | false |

### OpenAI 配置

| 环境变量 | 描述 | 默认值 |
|----------|------|--------|
| `OPENAI_API_KEY` | OpenAI API密钥 | - |
| `OPENAI_MODEL` | OpenAI模型 | gpt-4o |
| `OPENAI_BASE_URL` | OpenAI API基础URL | - |
| `OPENAI_MAX_TOKENS` | 最大Token数 | 4096 |
| `OPENAI_TEMPERATURE` | 温度参数 | 0.7 |

### Anthropic 配置

| 环境变量 | 描述 | 默认值 |
|----------|------|--------|
| `ANTHROPIC_API_KEY` | Anthropic API密钥 | - |
| `ANTHROPIC_MODEL` | Anthropic模型 | claude-sonnet-4-20250514 |
| `ANTHROPIC_MAX_TOKENS` | 最大Token数 | 4096 |

### Kimi Agent SDK 配置

#### 基础配置

| 环境变量 | 描述 | 默认值 |
|----------|------|--------|
| `KIMI_CLI_PATH` | Kimi CLI路径 | kimi |
| `KIMI_WORKING_DIR` | Kimi工作目录 | - |
| `KIMI_DEBUG` | Kimi调试模式 | false |
| `KIMI_TIMEOUT` | Kimi超时时间（秒） | 300 |

#### 重试配置

| 环境变量 | 描述 | 默认值 |
|----------|------|--------|
| `KIMI_MAX_RETRIES` | 最大重试次数 | 3 |
| `KIMI_INITIAL_RETRY_DELAY` | 初始重试延迟（秒） | 1.0 |
| `KIMI_MAX_RETRY_DELAY` | 最大重试延迟（秒） | 30.0 |
| `KIMI_RETRY_MULTIPLIER` | 重试延迟倍数 | 2.0 |

#### 速率限制配置

| 环境变量 | 描述 | 默认值 |
|----------|------|--------|
| `KIMI_REQUESTS_PER_MINUTE` | 每分钟最大请求数 | 60 |

#### 缓存配置

| 环境变量 | 描述 | 默认值 |
|----------|------|--------|
| `KIMI_ENABLE_CACHE` | 启用响应缓存 | true |
| `KIMI_CACHE_TTL` | 缓存过期时间（秒） | 3600 |
| `KIMI_CACHE_MAX_SIZE` | 缓存最大条目数 | 500 |

#### 熔断器配置

| 环境变量 | 描述 | 默认值 |
|----------|------|--------|
| `KIMI_CIRCUIT_FAILURE_THRESHOLD` | 触发熔断的连续失败次数 | 5 |
| `KIMI_CIRCUIT_SUCCESS_THRESHOLD` | 恢复所需的连续成功次数 | 3 |
| `KIMI_CIRCUIT_TIMEOUT` | 熔断器打开后的超时时间（秒） | 60.0 |

#### 监控配置

| 环境变量 | 描述 | 默认值 |
|----------|------|--------|
| `KIMI_ENABLE_MONITORING` | 启用监控 | true |

## Kimi Agent SDK 集成

本项目集成了[Kimi Agent SDK](https://github.com/MoonshotAI/kimi-agent-sdk)，提供月之暗面Kimi的Agent能力。

### 安装Kimi CLI

```bash
# 安装Kimi Agent SDK
pip install kimi-agent-sdk

# 或者安装Kimi CLI（参考官方文档）
# https://github.com/MoonshotAI/kimi-agent-sdk
```

### 基础使用

```python
from agent.kimi_client import KimiAgentClient, KimiConfig, get_kimi_client

# 使用全局客户端（单例模式）
client = get_kimi_client()

# 或创建自定义配置的实例
config = KimiConfig(
    timeout=600,
    max_retries=5,
    enable_cache=True,
    requests_per_minute=120
)
client = KimiAgentClient(config=config)

# 对话（自动启用缓存、重试、熔断保护）
response = await client.chat("帮我分析这段代码的问题")
print(response.content)
print(f"延迟: {response.latency_ms}ms, 缓存命中: {response.cached}")

# 禁用缓存的对话
response = await client.chat("获取最新信息", use_cache=False)

# 流式对话（支持回调）
async for chunk in client.stream_chat(
    "解释Python的装饰器",
    on_chunk=lambda c: print(c, end="", flush=True)
):
    pass

# 运行复杂任务（支持进度回调）
def on_progress(progress):
    print(f"进度: {progress['stage']}")

result = await client.run_task(
    "分析项目结构并生成文档",
    auto_approve=True,
    max_turns=20,
    on_progress=on_progress
)
print(f"状态: {result['status']}, 耗时: {result['duration_ms']}ms")
```

### 工具注册与执行

```python
from agent.kimi_client import get_kimi_client

client = get_kimi_client()

# 注册自定义工具（支持参数验证）
def add_numbers(a: int, b: int) -> int:
    return a + b

client.register_tool(
    name="add",
    handler=add_numbers,
    description="两数相加",
    parameters={
        "a": {"type": "integer", "description": "第一个数"},
        "b": {"type": "integer", "description": "第二个数"}
    },
    required=["a", "b"]
)

# 验证工具调用
valid, error = client.validate_tool_call("add", {"a": 1, "b": 2})

# 执行工具
result = await client.execute_tool("add", {"a": 3, "b": 5})
print(result)  # {"success": True, "result": 8}

# 获取所有工具定义
tools = client.get_tool_definitions()

# 注销工具
client.unregister_tool("add")
```

### 健康检查与统计

```python
from agent.kimi_client import get_kimi_client

client = get_kimi_client()

# 检查客户端健康状态
health = client.health_check()
print(f"健康状态: {health['status']}")
print(f"问题: {health['issues']}")

# 获取统计信息
stats = client.get_stats()
print(f"总请求数: {stats['total_requests']}")
print(f"成功率: {stats['success_rate']:.2%}")
print(f"平均延迟: {stats['avg_latency_ms']:.2f}ms")
print(f"缓存命中率: {stats['cache_stats']['hit_rate']:.2%}")
print(f"熔断器状态: {stats['circuit_breaker']['state']}")

# 重置统计
client.reset_stats()

# 清除缓存
await client.clear_cache()

# 重置熔断器
await client.reset_circuit_breaker()
```

### 错误处理

```python
from agent.kimi_client import (
    KimiAgentClient,
    KimiClientError,
    KimiTimeoutError,
    KimiRateLimitError,
    KimiErrorType
)

client = KimiAgentClient()

try:
    response = await client.chat("Hello")
except KimiTimeoutError as e:
    print(f"请求超时: {e.timeout}秒")
except KimiRateLimitError as e:
    print(f"速率限制, 请在 {e.retry_after}秒后重试")
except KimiClientError as e:
    print(f"错误类型: {e.error_type.value}")
    print(f"可重试: {e.retryable}")
    if e.original_error:
        print(f"原始错误: {e.original_error}")
```

### 生产级特性

Kimi客户端内置以下生产级特性：

| 特性 | 描述 | 配置项 |
|------|------|--------|
| **自动重试** | 带指数退避的重试机制 | `KIMI_MAX_RETRIES` |
| **速率限制** | 令牌桶算法控制请求频率 | `KIMI_REQUESTS_PER_MINUTE` |
| **响应缓存** | LRU + TTL 缓存策略 | `KIMI_ENABLE_CACHE`, `KIMI_CACHE_TTL` |
| **熔断保护** | 防止级联故障 | `KIMI_CIRCUIT_*` |
| **监控集成** | 追踪、指标、日志 | `KIMI_ENABLE_MONITORING` |
| **健康检查** | 实时状态监控 | - |

```mermaid
stateDiagram-v2
    [*] --> CLOSED: 初始状态
    CLOSED --> OPEN: 连续失败 >= 阈值
    OPEN --> HALF_OPEN: 超时后
    HALF_OPEN --> CLOSED: 连续成功 >= 阈值
    HALF_OPEN --> OPEN: 任一失败
```

## 记忆系统 (Memory System)

本项目实现了生产级的三层记忆架构，支持智能体的短期和长期记忆管理。

### 三层记忆架构

```mermaid
flowchart TB
    subgraph Working["工作记忆 (Working Memory)"]
        W1[当前任务上下文]
        W2[容量有限 LRU+优先级淘汰]
        W3[TTL自动过期]
    end
    
    subgraph Episodic["情景记忆 (Episodic Memory)"]
        E1[历史对话记录]
        E2[任务执行记录]
        E3[会话检索]
    end
    
    subgraph Semantic["语义记忆 (Semantic Memory)"]
        S1[长期知识存储]
        S2[向量索引/RAG检索]
        S3[去重和容量管理]
    end
    
    Working -->|整合 importance>=0.6| Episodic
    Episodic -->|整合 importance>=0.8| Semantic
    
    Input[新记忆] --> Working
    Semantic -->|持久化| Disk[(磁盘存储)]
    Disk -->|加载| Semantic
```

### 基础使用

```python
from agent.memory import MemorySystem, MemoryConfig, get_memory_system

# 方式1: 使用默认配置
memory = get_memory_system()

# 方式2: 自定义配置
config = MemoryConfig(
    working_capacity=50,
    max_conversations=200,
    semantic_max_items=20000,
    enable_persistence=True,
    persistence_path="./my_memory_store"
)
memory = MemorySystem(config=config)

# 启动后台任务（自动保存、自动整合）
await memory.start()

# 停止时保存
await memory.stop()
```

### 工作记忆

```python
# 添加到工作记忆
item_id = await memory.add_to_working(
    content="用户正在询问Python装饰器",
    task_id="task-001",
    session_id="session-abc",
    importance=0.8,  # 重要性影响淘汰优先级
    tags=["python", "decorator"]
)

# 获取任务相关上下文
context = await memory.get_working_context(task_id="task-001")

# 获取最近的记忆
recent = await memory.get_working_context(limit=10)

# 清空任务记忆
await memory.clear_working(task_id="task-001")
```

### 情景记忆

```python
# 创建对话
session_id = await memory.create_conversation(
    user_id="user-123",
    agent_id="agent-456",
    title="Python学习对话",
    tags=["education", "python"]
)

# 添加对话消息
await memory.add_conversation_message(session_id, "user", "什么是装饰器？")
await memory.add_conversation_message(session_id, "assistant", "装饰器是...")

# 获取对话历史
history = await memory.get_conversation_history(session_id, limit=20)

# 搜索对话
results = await memory.search_conversations(
    query="装饰器",
    user_id="user-123",
    limit=5
)
```

### 语义记忆

```python
# 添加知识
knowledge_id = await memory.add_knowledge(
    content="Python装饰器是一种设计模式，允许在不修改原函数的情况下扩展功能",
    metadata={"topic": "python", "category": "design_pattern"},
    importance=0.9,
    tags=["python", "decorator", "design_pattern"]
)

# 搜索知识（支持向量搜索，需配置embedding_func）
results = await memory.search_knowledge(
    query="如何扩展函数功能",
    limit=5,
    tags=["python"]
)

# 结果包含相关性分数
for item in results:
    print(f"内容: {item.content}")
    print(f"相关性: {item.relevance_score}")
```

### 上下文构建

```python
# 构建完整上下文
context = await memory.build_context(
    query="解释Python装饰器",
    session_id="session-abc",
    task_id="task-001",
    include_working=True,
    include_conversation=True,
    include_knowledge=True,
    working_limit=5,
    conversation_limit=10,
    knowledge_limit=3
)

print(context)
# {
#     "working": [...],
#     "conversation": [...],
#     "knowledge": [...],
#     "metadata": {"query": "...", "timestamp": "..."}
# }

# 构建RAG上下文（格式化字符串）
rag_context = await memory.build_rag_context(
    query="解释Python装饰器",
    max_tokens=2000,
    session_id="session-abc"
)
```

### 记忆整合

记忆系统支持自动将重要的工作记忆整合到长期记忆：

```python
# 手动触发整合
consolidated_count = await memory.consolidate()

# 整合规则：
# - importance >= 0.6 的工作记忆 → 情景记忆
# - importance >= 0.8 的工作记忆 → 语义记忆
```

### 持久化

```python
# 手动保存
await memory.save_to_disk()

# 手动加载
await memory.load_from_disk()

# 自动保存（配置 enable_persistence=True 和 auto_save_interval）
config = MemoryConfig(
    enable_persistence=True,
    persistence_path="./memory_store",
    auto_save_interval=300  # 每5分钟自动保存
)
```

### 健康检查与统计

```python
# 获取统计信息
stats = memory.get_stats()
print(f"工作记忆: {stats['working']['current_size']}/{stats['config']['working_capacity']}")
print(f"情景记忆: {stats['episodic']['current_conversations']} 对话")
print(f"语义记忆: {stats['semantic']['current_size']} 知识")

# 健康检查
health = memory.health_check()
print(f"状态: {health['status']}")  # healthy / degraded
print(f"问题: {health['issues']}")

# 清理过期记忆
cleaned = await memory.cleanup_expired()
print(f"清理: 工作记忆 {cleaned['working']} 条, 情景记忆 {cleaned['episodic']} 条")
```

### 配置选项

| 环境变量 | 描述 | 默认值 |
|----------|------|--------|
| `MEMORY_WORKING_CAPACITY` | 工作记忆容量 | 20 |
| `MEMORY_WORKING_TTL` | 工作记忆TTL（秒） | 3600 |
| `MEMORY_MAX_CONVERSATIONS` | 最大对话数 | 100 |
| `MEMORY_MAX_MESSAGES` | 每对话最大消息数 | 100 |
| `MEMORY_CONVERSATION_TTL_DAYS` | 对话保留天数 | 30 |
| `MEMORY_SIMILARITY_THRESHOLD` | 向量搜索相似度阈值 | 0.7 |
| `MEMORY_SEMANTIC_MAX_ITEMS` | 语义记忆最大条目 | 10000 |
| `MEMORY_ENABLE_PERSISTENCE` | 启用持久化 | false |
| `MEMORY_PERSISTENCE_PATH` | 持久化路径 | ./memory_store |
| `MEMORY_AUTO_SAVE_INTERVAL` | 自动保存间隔（秒） | 300 |
| `MEMORY_ENABLE_CONSOLIDATION` | 启用自动整合 | true |
| `MEMORY_CONSOLIDATION_INTERVAL` | 整合检查间隔（秒） | 600 |
| `MEMORY_CONSOLIDATION_THRESHOLD` | 触发整合的工作记忆数量 | 10 |
| `MEMORY_ENABLE_MONITORING` | 启用监控 | true |

### 生产级特性

| 特性 | 描述 |
|------|------|
| **三层架构** | 工作记忆、情景记忆、语义记忆分层管理 |
| **优先级淘汰** | 基于重要性、新近度、访问频率的智能淘汰 |
| **TTL过期** | 自动清理过期记忆 |
| **去重检测** | 语义记忆自动检测重复内容 |
| **记忆整合** | 自动将重要记忆迁移到长期存储 |
| **持久化** | JSON文件存储，支持自动保存 |
| **RAG支持** | 向量搜索和上下文构建 |
| **监控集成** | Metrics和统计信息 |
| **健康检查** | 实时监控记忆系统状态 |

```mermaid
stateDiagram-v2
    [*] --> WorkingMemory: 新记忆
    WorkingMemory --> WorkingMemory: 访问/更新
    WorkingMemory --> Evicted: 容量满/TTL过期
    WorkingMemory --> EpisodicMemory: 整合（重要性>=0.6）
    EpisodicMemory --> SemanticMemory: 整合（重要性>=0.8）
    SemanticMemory --> Disk: 持久化
    Disk --> SemanticMemory: 加载
    Evicted --> [*]
```

## 多智能体协作框架 (Multi-Agent System)

本项目实现了生产级的多智能体协作框架，支持监督者-工作者模式、多种通信机制和智能任务调度。

### 架构概览

```mermaid
flowchart TB
    subgraph MultiAgentSystem["多智能体系统"]
        Config[MultiAgentConfig]
        Memory[共享记忆系统]
        Channel[通信通道]
    end
    
    subgraph Supervisor["监督者智能体"]
        TaskQueue[优先级任务队列]
        Decomposer[任务分解器]
        Aggregator[结果聚合器]
        HealthCheck[健康监控]
    end
    
    subgraph Workers["工作智能体"]
        W1[研究员 Researcher]
        W2[开发者 Coder]
        W3[审核员 Reviewer]
        W4[分析师 Analyst]
    end
    
    Config --> Supervisor
    Memory --> Supervisor
    Memory --> Workers
    
    Supervisor --> TaskQueue
    TaskQueue --> Workers
    Workers -->|结果| Aggregator
    
    HealthCheck -->|心跳| Workers
    Channel -->|消息| Workers
    Channel -->|消息| Supervisor
```

### 基础使用

```python
from agent.multi_agent import (
    MultiAgentSystem, MultiAgentConfig, CommunicationType,
    AgentRole, create_research_team, create_dev_team
)

# 方式1: 使用预定义团队
system = create_research_team()
await system.start()

# 执行任务
result = await system.execute(
    "分析Python装饰器的实现原理",
    context={"language": "Chinese"}
)

print(f"成功: {result['success']}")
print(f"结果: {result['result']}")
print(f"子任务: {len(result['subtasks'])}")

await system.stop()

# 方式2: 自定义配置
config = MultiAgentConfig(
    default_task_timeout=120.0,
    max_task_retries=5,
    enable_memory=True,
    enable_monitoring=True
)

system = MultiAgentSystem(
    communication_type=CommunicationType.MESSAGE_PASSING,
    config=config
)

# 创建监督者
system.create_supervisor(
    name="项目经理",
    description="协调团队完成复杂任务"
)

# 添加工作者
system.create_worker(
    agent_id="researcher",
    name="调研专家",
    role=AgentRole.RESEARCHER,
    capabilities=["search", "analysis"],
    system_prompt="你是专业的技术调研专家..."
)

system.create_worker(
    agent_id="coder",
    name="高级开发",
    role=AgentRole.CODER,
    capabilities=["coding", "debugging"],
    system_prompt="你是资深全栈开发工程师..."
)
```

### 通信机制

支持三种通信模式：

```python
from agent.multi_agent import (
    CommunicationType, SharedMemoryChannel, MessageQueue, Blackboard
)

# 1. 共享内存通道 - 适合需要共享状态的场景
system = MultiAgentSystem(CommunicationType.SHARED_MEMORY)
channel = system.get_channel()
channel.set("shared_data", {"key": "value"})
data = channel.get("shared_data")

# 2. 消息队列 - 适合解耦的异步通信
system = MultiAgentSystem(CommunicationType.MESSAGE_PASSING)
# 支持优先级消息、死信队列

# 3. 黑板系统 - 适合需要订阅/发布的场景
system = MultiAgentSystem(CommunicationType.BLACKBOARD)
channel = system.get_channel()
channel.subscribe("agent_1", callback_func)
channel.write("result", {"output": "..."})
```

### 智能体角色

| 角色 | 说明 | 典型能力 |
|------|------|----------|
| `SUPERVISOR` | 监督者/协调者 | 任务分解、资源调度、结果聚合 |
| `RESEARCHER` | 研究员 | 信息搜索、数据收集、文献分析 |
| `CODER` | 开发者 | 编码实现、调试优化、代码审查 |
| `REVIEWER` | 审核员 | 质量检查、安全审计、合规验证 |
| `ANALYST` | 分析师 | 数据分析、报告撰写、趋势预测 |
| `WRITER` | 写作者 | 内容创作、文档编写、文案优化 |
| `PLANNER` | 规划者 | 任务规划、路径设计、资源评估 |
| `CRITIC` | 批评者 | 方案评估、问题发现、改进建议 |
| `EXECUTOR` | 执行者 | 任务执行、工具调用、自动化操作 |

### 预定义团队

```python
from agent.multi_agent import (
    create_research_team,    # 研究团队：研究员 + 分析师 + 审核员
    create_dev_team,         # 开发团队：开发者 + 审核员
    create_content_team,     # 内容团队：研究员 + 写作者 + 审核员
    create_planning_team     # 规划团队：规划者 + 执行者 + 批评者
)

# 研究团队 - 适合信息收集和分析任务
research_team = create_research_team()
result = await research_team.execute("调研AI Agent的最新发展趋势")

# 开发团队 - 适合代码相关任务
dev_team = create_dev_team()
result = await dev_team.execute("实现一个Redis连接池")

# 内容团队 - 适合内容创作任务
content_team = create_content_team()
result = await content_team.execute("撰写关于云原生架构的技术博客")

# 规划团队 - 适合复杂任务规划和执行
planning_team = create_planning_team()
result = await planning_team.execute("设计一个微服务迁移方案")
```

### 自定义任务处理器

```python
from agent.multi_agent import WorkerAgent, AgentTask, AgentProfile

async def custom_task_handler(task: AgentTask, profile: AgentProfile) -> dict:
    """自定义任务处理逻辑"""
    # 获取任务上下文
    context = task.context.get("memory", {})
    
    # 执行业务逻辑
    result = await my_business_logic(task.description, context)
    
    return {
        "output": result,
        "agent_id": profile.agent_id,
        "metadata": {"custom": True}
    }

# 设置自定义处理器
worker = system.create_worker(
    agent_id="custom_worker",
    name="自定义工作者",
    role=AgentRole.EXECUTOR,
    task_handler=custom_task_handler
)
```

### 健康检查与统计

```python
# 系统健康检查
health = system.health_check()
print(f"状态: {health['status']}")  # healthy / degraded
print(f"问题: {health['issues']}")
print(f"工作者: {health['workers']}")

# 获取统计信息
stats = system.get_stats()
print(f"总执行数: {stats['total_executions']}")
print(f"成功率: {stats['successful_executions'] / stats['total_executions']:.2%}")
print(f"工作者数: {stats['worker_count']}")

# 单个工作者统计
for agent_id, worker_stats in stats['workers'].items():
    print(f"{agent_id}: 成功率={worker_stats['stats']['success_rate']:.2%}")
```

### 配置选项

| 配置项 | 描述 | 默认值 |
|--------|------|--------|
| `default_task_timeout` | 任务默认超时（秒） | 60.0 |
| `max_task_retries` | 最大重试次数 | 3 |
| `task_retry_delay` | 重试延迟（秒） | 1.0 |
| `message_timeout` | 消息超时（秒） | 30.0 |
| `max_message_queue_size` | 消息队列最大长度 | 1000 |
| `max_concurrent_tasks` | 最大并发任务数 | 10 |
| `worker_heartbeat_interval` | 心跳间隔（秒） | 10.0 |
| `enable_memory` | 启用记忆系统 | true |
| `share_memory_between_agents` | 智能体间共享记忆 | true |
| `enable_monitoring` | 启用监控 | true |
| `health_check_interval` | 健康检查间隔（秒） | 30.0 |

### 生产级特性

| 特性 | 描述 |
|------|------|
| **优先级任务队列** | 基于优先级的任务调度 |
| **智能负载均衡** | 根据工作者状态和能力分配任务 |
| **死锁检测** | 自动检测和处理任务死锁 |
| **心跳机制** | 监控工作者健康状态 |
| **任务重试** | 指数退避重试策略 |
| **超时控制** | 任务级别的超时管理 |
| **记忆共享** | 智能体间共享上下文 |
| **监控集成** | 指标追踪和日志记录 |

## 编排引擎 (Orchestrator)

本项目实现了生产级的DAG编排引擎，支持技能调度、流程编排、异常处理和熔断降级。

### 架构概览

```mermaid
flowchart TB
    subgraph Orchestrator["编排引擎"]
        Config[OrchestratorConfig]
        Memory[记忆系统]
        Skills[技能注册中心]
        Queue[执行队列]
    end
    
    subgraph DAG["DAG流程"]
        Nodes[任务节点]
        CB[熔断器]
        Retry[重试策略]
    end
    
    subgraph Execution["执行实例"]
        E1[DAGExecution]
        Context[上下文]
        Results[结果]
    end
    
    Config --> Orchestrator
    Memory --> Orchestrator
    Skills --> Orchestrator
    
    Orchestrator --> Queue
    Queue --> DAG
    DAG --> Execution
    
    CB -->|保护| Nodes
    Retry -->|重试| Nodes
```

### 基础使用

```python
from agent.orchestrator import (
    Orchestrator, OrchestratorConfig, DAGBuilder, RetryPolicy,
    ExecutionPriority, get_orchestrator
)

# 创建编排引擎
config = OrchestratorConfig(
    default_timeout=60.0,
    max_concurrent_executions=10,
    enable_memory=True,
    enable_skill_selection=True
)
orch = Orchestrator(config=config)
await orch.start()

# 定义任务处理函数
async def fetch_data(context, params):
    return {"data": "fetched_data"}

async def process_data(context, params):
    data = context.get("fetch", {}).get("result", {}).get("data")
    return {"processed": f"processed_{data}"}

async def save_result(context, params):
    processed = context.get("process", {}).get("result", {}).get("processed")
    return {"saved": True, "content": processed}

# 使用DAGBuilder构建流程
dag = (DAGBuilder("data_pipeline", "数据处理流程", version="1.0.0")
    .add_task("获取数据", fetch_data, node_id="fetch")
    .add_task("处理数据", process_data, dependencies=["fetch"], node_id="process")
    .add_task("保存结果", save_result, dependencies=["process"], node_id="save")
    .set_default_timeout(30.0)
    .set_default_retry(RetryPolicy(max_retries=3))
    .build())

# 注册并执行
orch.register_dag(dag)
execution = await orch.execute_dag("data_pipeline", {"source": "api"})

print(f"状态: {execution.status.value}")
print(f"结果: {execution.node_results}")
print(f"耗时: {execution.execution_time:.2f}s")

await orch.stop()
```

### 链式API

```python
# 使用 then() 进行链式构建
dag = (DAGBuilder("chain_example", "链式示例")
    .add_task("步骤1", step1_handler)
    .then("步骤2", step2_handler)  # 自动依赖上一个节点
    .then("步骤3", step3_handler)
    .build())

# 使用技能节点
dag = (DAGBuilder("skill_example", "技能示例")
    .add_skill("文本摘要", skill_id="text_summary", skill_params={"max_length": 200})
    .then_skill("情感分析", skill_id="text_sentiment")
    .build())
```

### 条件分支和并行

```python
# 条件分支
dag = (DAGBuilder("conditional", "条件分支示例")
    .add_task("检查条件", check_handler, node_id="check")
    .add_condition(
        "分支",
        condition=lambda ctx: ctx["check"]["result"]["value"] > 10,
        if_true_node="process_high",
        if_false_node="process_low",
        dependencies=["check"]
    )
    .add_task("处理高值", process_high, node_id="process_high")
    .add_task("处理低值", process_low, node_id="process_low")
    .build())

# 扇出-扇入模式
from agent.orchestrator import create_fan_out_fan_in_dag

dag = create_fan_out_fan_in_dag(
    "fan_dag", "并行处理",
    start_task=("开始", start_handler),
    parallel_tasks=[
        ("并行任务1", task1_handler),
        ("并行任务2", task2_handler),
        ("并行任务3", task3_handler),
    ],
    end_task=("汇总", aggregate_handler)
)
```

### 熔断器

```python
from agent.orchestrator import CircuitBreaker, CircuitState

# 获取熔断器
cb = orch.get_circuit_breaker("external_api")

# 熔断器状态
print(f"状态: {cb.state.value}")  # closed / open / half_open
print(f"失败次数: {cb.failure_count}")

# 强制操作
cb.force_open()   # 强制打开熔断
cb.force_close()  # 强制关闭熔断

# 获取统计
stats = cb.get_stats()
print(f"总调用: {stats['total_calls']}")
print(f"失败率: {stats['failure_rate']:.2%}")

# 设置回调
cb.on_open = lambda c: notify_alert(f"熔断器 {c.name} 已打开")
cb.on_close = lambda c: notify_recovery(f"熔断器 {c.name} 已恢复")
```

```mermaid
stateDiagram-v2
    [*] --> CLOSED: 初始状态
    CLOSED --> OPEN: 连续失败 >= failure_threshold
    OPEN --> HALF_OPEN: timeout 后
    HALF_OPEN --> CLOSED: 连续成功 >= success_threshold
    HALF_OPEN --> OPEN: 任一失败
    
    note right of CLOSED: 正常执行\n记录失败次数
    note right of OPEN: 拒绝请求\n等待超时
    note right of HALF_OPEN: 尝试恢复\n限制请求
```

### 重试策略

```python
from agent.orchestrator import RetryPolicy

# 创建重试策略
retry = RetryPolicy(
    max_retries=3,
    initial_delay=1.0,
    max_delay=60.0,
    exponential_base=2.0,
    jitter=True,  # 添加随机抖动
    retry_on_timeout=True,
    retryable_exceptions=["ConnectionError", "TimeoutError"]
)

# 应用到节点
dag = (DAGBuilder("retry_example", "重试示例")
    .add_task("可能失败的任务", risky_handler, retry_policy=retry)
    .build())

# 或设置为默认策略
dag = (DAGBuilder("retry_default", "默认重试")
    .set_default_retry(retry)
    .add_task("任务1", handler1)
    .add_task("任务2", handler2)
    .build())
```

### 降级处理

```python
async def main_handler(context, params):
    # 主逻辑
    return await call_external_api(params)

async def fallback_handler(context, error):
    # 降级逻辑
    return {"fallback": True, "cached_result": get_cached_result()}

dag = (DAGBuilder("fallback_example", "降级示例")
    .add_task(
        "外部API调用",
        main_handler,
        fallback=fallback_handler,
        timeout=10.0
    )
    .build())
```

### 执行管理

```python
# 列出执行记录
executions = await orch.list_executions(dag_id="my_dag", limit=10)

# 取消执行
await orch.cancel_execution(execution_id)

# 重试失败的执行
new_execution = await orch.retry_execution(execution_id)

# 获取执行历史
history = orch.get_execution_history(dag_id="my_dag", limit=100)
```

### 健康检查与统计

```python
# 健康检查
health = orch.health_check()
print(f"状态: {health['status']}")
print(f"活跃执行: {health['active_executions']}")
print(f"队列长度: {health['queued_executions']}")
print(f"打开的熔断器: {health['issues']}")

# 获取统计
stats = await orch.get_stats()
print(f"总执行数: {stats['total_executions']}")
print(f"成功率: {stats['successful_executions'] / stats['total_executions']:.2%}")
print(f"总重试次数: {stats['total_retries']}")
print(f"总降级次数: {stats['total_fallbacks']}")

# DAG级别统计
for dag_id, dag_stats in stats['dag_stats'].items():
    print(f"{dag_id}: 平均耗时={dag_stats['avg_execution_time']:.2f}s")
```

### 配置选项

| 配置项 | 描述 | 默认值 |
|--------|------|--------|
| `default_timeout` | 默认超时（秒） | 60.0 |
| `max_concurrent_executions` | 最大并发执行数 | 10 |
| `max_concurrent_nodes` | 每个DAG最大并发节点数 | 5 |
| `execution_queue_size` | 执行队列大小 | 100 |
| `default_max_retries` | 默认最大重试次数 | 3 |
| `default_initial_delay` | 默认初始重试延迟（秒） | 1.0 |
| `default_failure_threshold` | 默认熔断失败阈值 | 5 |
| `default_circuit_timeout` | 默认熔断超时（秒） | 30.0 |
| `enable_memory` | 启用记忆系统 | true |
| `save_execution_history` | 保存执行历史 | true |
| `enable_persistence` | 启用持久化 | true |
| `enable_skill_selection` | 启用技能选择 | true |

### 预定义DAG模板

```python
from agent.orchestrator import (
    create_sequential_dag,
    create_parallel_dag,
    create_fan_out_fan_in_dag
)

# 顺序执行DAG
seq_dag = create_sequential_dag(
    "sequential", "顺序执行",
    tasks=[("步骤1", handler1), ("步骤2", handler2), ("步骤3", handler3)]
)

# 并行执行DAG
par_dag = create_parallel_dag(
    "parallel", "并行执行",
    tasks=[("任务A", handlerA), ("任务B", handlerB), ("任务C", handlerC)]
)

# 扇出-扇入DAG
fan_dag = create_fan_out_fan_in_dag(
    "fan", "扇出扇入",
    start_task=("开始", start),
    parallel_tasks=[("并行1", p1), ("并行2", p2)],
    end_task=("汇总", end)
)
```

### 生产级特性

| 特性 | 描述 |
|------|------|
| **DAG编排** | 支持复杂的任务依赖关系 |
| **技能绑定** | 自动选择和调用技能 |
| **优先级队列** | 基于优先级的执行调度 |
| **并发控制** | 限制并发执行数量 |
| **熔断降级** | 防止级联故障 |
| **指数退避重试** | 智能重试策略 |
| **超时控制** | 节点和DAG级别超时 |
| **记忆集成** | 自动保存执行上下文 |
| **持久化** | DAG定义和执行历史持久化 |
| **监控集成** | 追踪、指标、日志 |

```mermaid
sequenceDiagram
    participant Client
    participant Orchestrator
    participant DAG
    participant Node
    participant CircuitBreaker
    participant Skill
    
    Client->>Orchestrator: execute_dag()
    Orchestrator->>DAG: 创建执行实例
    
    loop 每个就绪节点
        Orchestrator->>CircuitBreaker: can_execute?
        alt 熔断器打开
            CircuitBreaker-->>Node: 执行降级
        else 熔断器关闭
            Orchestrator->>Node: 执行任务
            alt 是技能节点
                Node->>Skill: execute_skill()
                Skill-->>Node: 结果
            else 是普通任务
                Node->>Node: 执行handler
            end
            alt 成功
                Node-->>CircuitBreaker: record_success
            else 失败
                Node-->>CircuitBreaker: record_failure
                Node->>Node: 重试（如果允许）
            end
        end
        Node-->>Orchestrator: 更新状态
    end
    
    Orchestrator->>DAG: 聚合结果
    Orchestrator-->>Client: 返回执行结果
```

## 规划模块 (Planner)

本项目实现了生产级的任务规划模块，支持多种规划策略、记忆系统集成、步骤重试和并行执行。

### 架构概览

```mermaid
flowchart TB
    subgraph Planner["规划器 (Planner)"]
        Config[PlannerConfig]
        Memory[记忆系统]
        Skills[技能注册中心]
        LLM[LLM客户端]
    end
    
    subgraph Plan["执行计划 (Plan)"]
        Steps[步骤列表]
        Context[上下文]
        Trace[追踪信息]
    end
    
    subgraph Executor["执行器 (PlanExecutor)"]
        Queue[步骤队列]
        Retry[重试机制]
        Callbacks[回调钩子]
    end
    
    Config --> Planner
    Memory --> Planner
    Skills --> Planner
    LLM --> Planner
    
    Planner -->|create_plan| Plan
    Plan --> Steps
    Steps --> Executor
    
    Executor --> Retry
    Executor --> Callbacks
    
    Memory -->|上下文| Plan
    Skills -->|技能步骤| Steps
```

### 规划策略

| 策略 | 说明 | 适用场景 |
|------|------|----------|
| `ZERO_SHOT` | 直接执行 | 简单、明确的任务 |
| `REACT` | 思考-行动循环 | 需要动态决策的任务 |
| `PLAN_EXECUTE` | 先规划再执行 | 可预定义步骤的任务 |
| `TREE_OF_THOUGHT` | 思维树探索 | 需要多路径探索的任务 |
| `HIERARCHICAL` | 层次化规划 | 复杂、多阶段的任务 |
| `ADAPTIVE` | 自适应规划 | 自动选择最佳策略 |

### 基础使用

```python
from agent.planner import (
    Planner, PlanExecutor, PlannerConfig,
    PlanningStrategy, StepPriority,
    get_planner, init_planner, create_and_execute_plan
)

# 方式1: 使用全局规划器
planner = get_planner()

# 方式2: 自定义配置
config = PlannerConfig(
    default_max_steps=20,
    default_step_timeout=60.0,
    max_retries_per_step=3,
    enable_memory=True,
    enable_parallel_execution=True
)
planner = init_planner(
    llm_client=your_llm,
    config=config,
    memory_system=memory,
    skill_registry=skills
)

# 创建计划
plan = await planner.create_plan(
    task="分析用户数据并生成报告",
    strategy=PlanningStrategy.PLAN_EXECUTE,
    priority=StepPriority.HIGH,
    context={"user_id": "123"},
    tags=["analysis", "report"]
)

print(f"计划ID: {plan.plan_id}")
print(f"步骤数: {len(plan.steps)}")
print(f"策略: {plan.strategy.value}")
```

### 计划执行

```python
from agent.planner import PlanExecutor, execute_plan, register_step_executor

# 创建执行器
executor = PlanExecutor(planner=planner, config=config)

# 注册步骤执行器
async def analyze_handler(step):
    """分析步骤处理"""
    data = step.action_input.get("data", {})
    # 执行分析逻辑
    return {"analysis_result": "..."}

async def generate_handler(step):
    """生成步骤处理"""
    return {"report": "生成的报告内容"}

executor.register_step_executor("analyze", analyze_handler)
executor.register_step_executor("generate", generate_handler)

# 执行计划
result = await executor.execute(plan)

print(f"状态: {result.status.value}")
print(f"进度: {result.progress:.1%}")
print(f"耗时: {result.execution_time:.2f}s")
print(f"结果: {result.final_result}")

# 或使用便捷函数
result = await execute_plan(plan)
```

### 回调钩子

```python
# 设置回调
def on_plan_start(plan):
    print(f"计划开始: {plan.plan_id}")

def on_plan_complete(plan):
    print(f"计划完成: {plan.status.value}")

def on_step_start(plan, step):
    print(f"步骤开始: {step.description}")

def on_step_complete(plan, step):
    print(f"步骤完成: {step.step_id}, 耗时: {step.execution_time:.2f}s")

def on_step_error(plan, step, error):
    print(f"步骤失败: {step.step_id}, 错误: {error}")

def on_progress(plan, progress):
    print(f"进度: {progress:.1%}")

executor.set_callbacks(
    on_plan_start=on_plan_start,
    on_plan_complete=on_plan_complete,
    on_step_start=on_step_start,
    on_step_complete=on_step_complete,
    on_step_error=on_step_error,
    on_progress=on_progress
)
```

### 步骤类型

```python
from agent.planner import Plan, StepType, StepPriority

plan = Plan(task="复杂任务")

# 1. 普通任务步骤
step1 = plan.add_step(
    description="获取数据",
    action="fetch",
    action_input={"source": "api"},
    timeout=30.0,
    max_retries=3,
    is_critical=True
)

# 2. 技能步骤
step2 = plan.add_skill_step(
    description="文本摘要",
    skill_id="text_summary",
    skill_params={"max_length": 200},
    dependencies=[step1.step_id]
)

# 3. 决策步骤
step3 = plan.add_decision_step(
    description="判断是否需要深入分析",
    condition="result.confidence < 0.8",
    if_true_steps=["deep_analysis"],
    if_false_steps=["quick_summary"],
    dependencies=[step2.step_id]
)

# 4. 检查点
checkpoint = plan.add_checkpoint(
    description="中间结果保存",
    dependencies=[step2.step_id]
)
```

### 并行执行

```python
# 配置并行执行
config = PlannerConfig(
    enable_parallel_execution=True,
    max_parallel_steps=5
)

plan = Plan(task="并行任务", max_parallel_steps=3)

# 添加独立步骤（无依赖，可并行）
step_a = plan.add_step(description="任务A", action="task_a")
step_b = plan.add_step(description="任务B", action="task_b")
step_c = plan.add_step(description="任务C", action="task_c")

# 添加汇总步骤（依赖上述步骤）
plan.add_step(
    description="汇总结果",
    action="aggregate",
    dependencies=[step_a.step_id, step_b.step_id, step_c.step_id]
)

# 获取就绪步骤
ready_steps = plan.get_ready_steps()
print(f"可并行执行的步骤: {len(ready_steps)}")  # 输出: 3
```

### 重试机制

```python
# 步骤级别重试配置
step = plan.add_step(
    description="可能失败的步骤",
    action="risky_action",
    max_retries=3,       # 最大重试次数
    timeout=30.0         # 超时时间
)

# 手动设置重试延迟
step.retry_delay = 2.0  # 初始延迟2秒，指数退避

# 检查重试状态
if step.can_retry():
    print(f"可重试，当前重试次数: {step.retry_count}")
```

### 计划持久化

```python
# 配置持久化
config = PlannerConfig(
    enable_persistence=True,
    persistence_path="./data/plans"
)
planner = Planner(config=config)

# 创建计划（自动保存）
plan = await planner.create_plan(task="持久化测试")

# 手动保存
await planner._save_plan(plan)

# 加载计划
loaded_plan = await planner.load_plan(plan.plan_id)

# 序列化/反序列化
plan_json = plan.to_json()
restored_plan = Plan.from_dict(json.loads(plan_json))
```

### 记忆集成

```python
from agent.planner import Planner, PlannerConfig
from agent.memory import get_memory_system

# 启用记忆集成
config = PlannerConfig(
    enable_memory=True,
    load_context_from_memory=True,  # 从记忆加载上下文
    save_plan_to_memory=True        # 保存计划到记忆
)

planner = Planner(
    config=config,
    memory_system=get_memory_system()
)

# 创建计划时自动加载相关记忆
plan = await planner.create_plan(
    task="继续上次的数据分析工作"
)

# 记忆上下文会自动注入
print(plan.memory_context)
```

### 健康检查与统计

```python
# 规划器健康检查
health = planner.health_check()
print(f"状态: {health['status']}")  # healthy / degraded
print(f"问题: {health['issues']}")
print(f"活跃计划: {health['running_plans']}")

# 获取统计
stats = planner.get_stats()
print(f"创建计划数: {stats['total_plans_created']}")
print(f"执行计划数: {stats['total_plans_executed']}")
print(f"成功数: {stats['total_plans_succeeded']}")
print(f"总规划耗时: {stats['total_planning_time']:.2f}s")

# 执行器统计
exec_stats = executor.get_stats()
print(f"总执行数: {exec_stats['total_executions']}")
print(f"总重试数: {exec_stats['total_retries']}")
print(f"注册的执行器: {exec_stats['registered_executors']}")
```

### 自适应规划

```python
# 使用自适应策略（自动选择最佳规划策略）
plan = await planner.create_plan(
    task="这是一个复杂的多步骤任务，需要分析大量数据并生成详细报告",
    strategy=PlanningStrategy.ADAPTIVE
)

# 系统会根据任务复杂度自动选择：
# - simple -> ZERO_SHOT
# - medium -> PLAN_EXECUTE
# - complex -> HIERARCHICAL
print(f"选择的策略: {plan.strategy.value}")
```

### 配置选项

| 配置项 | 描述 | 默认值 |
|--------|------|--------|
| `default_max_steps` | 默认最大步骤数 | 20 |
| `default_step_timeout` | 默认步骤超时（秒） | 60.0 |
| `max_retries_per_step` | 每步最大重试次数 | 3 |
| `retry_delay` | 初始重试延迟（秒） | 1.0 |
| `max_parallel_steps` | 最大并行步骤数 | 5 |
| `enable_parallel_execution` | 启用并行执行 | true |
| `enable_memory` | 启用记忆系统 | true |
| `save_plan_to_memory` | 保存计划到记忆 | true |
| `load_context_from_memory` | 从记忆加载上下文 | true |
| `enable_monitoring` | 启用监控 | true |
| `enable_persistence` | 启用持久化 | false |
| `persistence_path` | 持久化路径 | ./data/plans |
| `planning_temperature` | 规划LLM温度 | 0.7 |
| `execution_temperature` | 执行LLM温度 | 0.3 |

### 生产级特性

| 特性 | 描述 |
|------|------|
| **多策略规划** | 支持6种规划策略，适应不同场景 |
| **自适应选择** | 根据任务复杂度自动选择策略 |
| **层次化规划** | 支持任务分解为多层子任务 |
| **优先级调度** | 基于优先级的步骤执行顺序 |
| **并行执行** | 自动检测可并行的步骤 |
| **重试机制** | 指数退避重试策略 |
| **超时控制** | 步骤级别的超时管理 |
| **技能绑定** | 自动绑定和调用技能 |
| **记忆集成** | 自动加载/保存上下文 |
| **回调钩子** | 全面的生命周期回调 |
| **持久化** | 计划保存和恢复 |
| **监控集成** | 追踪、指标、日志 |

```mermaid
stateDiagram-v2
    [*] --> PENDING: 创建计划
    PENDING --> RUNNING: 开始执行
    RUNNING --> RUNNING: 执行步骤
    
    state RUNNING {
        [*] --> ExecuteStep
        ExecuteStep --> CheckRetry: 失败
        CheckRetry --> ExecuteStep: 可重试
        CheckRetry --> StepFailed: 不可重试
        ExecuteStep --> StepSuccess: 成功
        StepSuccess --> [*]: 还有步骤
        StepFailed --> [*]: 非关键步骤
    }
    
    RUNNING --> SUCCESS: 所有步骤完成
    RUNNING --> FAILED: 关键步骤失败
    RUNNING --> CANCELLED: 取消执行
    RUNNING --> TIMEOUT: 超时
    
    SUCCESS --> [*]
    FAILED --> [*]
    CANCELLED --> [*]
    TIMEOUT --> [*]
```

```mermaid
sequenceDiagram
    participant Client
    participant Planner
    participant Memory
    participant LLM
    participant Executor
    participant Handler
    
    Client->>Planner: create_plan(task)
    Planner->>Memory: 加载上下文
    Memory-->>Planner: 记忆上下文
    Planner->>LLM: 生成计划步骤
    LLM-->>Planner: 步骤列表
    Planner->>Memory: 保存计划
    Planner-->>Client: Plan
    
    Client->>Executor: execute(plan)
    
    loop 每个就绪步骤
        Executor->>Executor: get_ready_steps()
        
        par 并行执行
            Executor->>Handler: 执行步骤
            alt 成功
                Handler-->>Executor: 结果
                Executor->>Executor: 回调 on_step_complete
            else 失败
                Handler-->>Executor: 错误
                alt 可重试
                    Executor->>Handler: 重试（指数退避）
                else 不可重试
                    Executor->>Executor: 回调 on_step_error
                end
            end
        end
        
        Executor->>Executor: 回调 on_progress
    end
    
    Executor->>Memory: 保存执行结果
    Executor-->>Client: 执行结果
```

## RAG 知识检索引擎

本项目实现了生产级的 RAG (Retrieval-Augmented Generation) 知识检索引擎，支持混合检索、查询扩展、重排序和记忆系统集成。

### 架构概览

```mermaid
flowchart TB
    subgraph RAGEngine["RAG 引擎"]
        Config[RAGConfig]
        Memory[记忆系统]
        Monitor[监控]
    end
    
    subgraph Indexing["索引管道"]
        Splitter[TextSplitter]
        Embedder[EmbeddingModel]
        VStore[VectorStore]
        BM25[BM25Index]
    end
    
    subgraph Retrieval["检索管道"]
        Expander[QueryExpander]
        Hybrid[HybridRetriever]
        Reranker[Reranker]
    end
    
    subgraph Generation["生成管道"]
        Context[上下文构建]
        Generator[LLM生成]
        Cache[结果缓存]
    end
    
    Document[文档] --> Splitter
    Splitter --> Embedder
    Embedder --> VStore
    Splitter --> BM25
    
    Query[查询] --> Expander
    Expander --> Hybrid
    Hybrid --> VStore
    Hybrid --> BM25
    Hybrid --> Reranker
    
    Reranker --> Context
    Context --> Generator
    Generator --> Cache
    Cache --> Response[响应]
```

### 检索策略

| 策略 | 说明 | 适用场景 |
|------|------|----------|
| `VECTOR` | 纯向量检索 | 语义相似度查询 |
| `BM25` | 关键词检索 | 精确匹配查询 |
| `HYBRID` | 混合检索 | 综合查询（推荐） |

### 索引策略

| 策略 | 说明 | 适用场景 |
|------|------|----------|
| `CHUNK_BASED` | 按固定大小切分 | 通用场景 |
| `SEMANTIC` | 按语义段落切分 | 结构化文档 |
| `HIERARCHICAL` | 多级摘要索引 | 长文档 |
| `SENTENCE` | 按句子切分 | 精细检索 |
| `SLIDING_WINDOW` | 滑动窗口切分 | 上下文连续性 |

### 基础使用

```python
from agent.rag import (
    RAGEngine, RAGConfig, DocumentType,
    index_document, rag_query, rag_retrieve,
    get_rag_stats, rag_health_check
)

# 方式1: 使用默认配置
from agent.rag import get_rag_engine
engine = get_rag_engine()

# 方式2: 自定义配置
config = RAGConfig(
    chunk_size=500,
    chunk_overlap=50,
    enable_hybrid_search=True,
    enable_query_expansion=True,
    enable_cache=True,
    enable_persistence=True,
    persistence_path="./data/rag_store"
)
engine = RAGEngine(config=config)

# 索引文档
doc_id = await engine.index_document(
    content="Python 是一种流行的编程语言。它简单易学，功能强大。",
    metadata={"topic": "programming", "language": "zh"},
    doc_type=DocumentType.TEXT,
    source="tutorial",
    tags=["python", "programming"]
)

print(f"文档ID: {doc_id}")
```

### 文档管理

```python
# 批量索引
documents = [
    {"content": "文档1内容...", "metadata": {"topic": "A"}, "tags": ["tag1"]},
    {"content": "文档2内容...", "metadata": {"topic": "B"}, "tags": ["tag2"]},
]
doc_ids = await engine.index_documents(documents, batch_size=10)

# 更新文档
await engine.update_document(
    doc_id="existing_doc_id",
    content="更新后的内容...",
    metadata={"updated": True}
)

# 删除文档
await engine.delete_document(doc_id)

# 获取文档
doc = engine.get_document(doc_id)

# 列出文档
docs = engine.list_documents(
    status=DocumentStatus.INDEXED,
    tags=["python"],
    limit=100
)
```

### 检索操作

```python
# 简单检索
results = await engine.retrieve(
    query="Python 有什么特点?",
    top_k=5
)

for result in results:
    print(f"[{result.rank}] 得分: {result.score:.3f}")
    print(f"    方法: {result.retrieval_method.value}")
    print(f"    内容: {result.chunk.content[:100]}...")

# 高级检索
results = await engine.retrieve(
    query="Python 编程",
    top_k=10,
    filters={"topic": "programming"},  # 元数据过滤
    rerank=True,                        # 启用重排序
    use_hybrid=True,                    # 启用混合检索
    expand_query=True                   # 启用查询扩展
)
```

### RAG 查询

```python
# 设置生成器（可选，用于答案生成）
async def llm_generator(query: str, context: str) -> str:
    # 调用 LLM 生成答案
    prompt = f"基于以下信息回答问题：\n\n{context}\n\n问题：{query}"
    response = await llm_client.chat([{"role": "user", "content": prompt}])
    return response.content

engine.set_generator(llm_generator)

# 完整 RAG 查询
response = await engine.query(
    query="Python 和 JavaScript 有什么区别?",
    top_k=5,
    generate=True,   # 启用答案生成
    use_cache=True   # 启用缓存
)

print(f"答案: {response.answer}")
print(f"来源数: {len(response.sources)}")
print(f"检索耗时: {response.metrics['retrieve_time']:.3f}s")
print(f"生成耗时: {response.metrics.get('generate_time', 0):.3f}s")
print(f"缓存命中: {response.cached}")

# 仅检索模式
response = await engine.query(
    query="Python 是什么?",
    generate=False  # 不生成答案
)
```

### 查询扩展

```python
from agent.rag import QueryExpander

# 查询扩展器自动生成查询变体
expander = QueryExpander(max_expansions=3)

queries = await expander.expand("Python 编程入门")
# 输出示例:
# ["Python 编程入门", "Python 初学者教程", "如何学习 Python"]

# 在 RAG 查询中自动使用
response = await engine.query(
    query="Python 编程入门",
    # 启用查询扩展后，会同时检索多个变体查询的结果
)
print(f"扩展查询: {response.rewritten_queries}")
```

### 混合检索

```python
from agent.rag import HybridRetriever

# 混合检索结合向量和 BM25
# 使用 RRF (Reciprocal Rank Fusion) 合并结果
results = await engine.retrieve(
    query="Python 数据分析",
    use_hybrid=True  # 启用混合检索
)

for result in results:
    print(f"得分: {result.score:.3f}")
    print(f"  向量得分: {result.vector_score:.3f}")
    print(f"  BM25得分: {result.bm25_score:.3f}")
    print(f"  解释: {result.explanation}")
```

### 重排序

```python
from agent.rag import Reranker

reranker = Reranker(
    use_cross_encoder=False,  # 使用关键词重排序
    keyword_weight=0.3,
    vector_weight=0.7
)

# 重排序结果
reranked = await reranker.rerank(
    query="Python 特点",
    results=results,
    top_k=5,
    use_mmr=True,     # 使用 MMR 增加多样性
    diversity=0.5     # 多样性权重
)
```

### 健康检查与统计

```python
# 获取统计
stats = engine.get_stats()
print(f"文档数: {stats['documents']}")
print(f"块数: {stats['chunks']}")
print(f"查询数: {stats['total_queries']}")
print(f"缓存命中率: {stats['cache_hit_rate']:.2%}")
print(f"平均查询时间: {stats['avg_query_time']:.3f}s")

# 嵌入模型统计
emb_stats = stats['embedding_stats']
print(f"嵌入缓存命中率: {emb_stats['cache_hit_rate']:.2%}")
print(f"API调用数: {emb_stats['api_calls']}")

# 健康检查
health = engine.health_check()
print(f"状态: {health['status']}")  # healthy / degraded
print(f"问题: {health['issues']}")

# 清除缓存
engine.clear_cache()
```

### 配置选项

| 配置项 | 描述 | 默认值 |
|--------|------|--------|
| `chunk_size` | 切分块大小 | 500 |
| `chunk_overlap` | 块重叠大小 | 50 |
| `index_strategy` | 索引策略 | chunk_based |
| `default_top_k` | 默认返回数量 | 5 |
| `similarity_threshold` | 最低相似度阈值 | 0.5 |
| `enable_hybrid_search` | 启用混合检索 | true |
| `bm25_weight` | BM25 权重 | 0.3 |
| `vector_weight` | 向量检索权重 | 0.7 |
| `enable_query_expansion` | 启用查询扩展 | true |
| `max_expansion_queries` | 最大扩展查询数 | 3 |
| `enable_rerank` | 启用重排序 | true |
| `use_cross_encoder` | 使用交叉编码器 | false |
| `enable_cache` | 启用缓存 | true |
| `cache_ttl` | 缓存过期时间（秒） | 3600 |
| `cache_max_size` | 缓存最大条目 | 1000 |
| `embedding_model` | 嵌入模型名称 | text-embedding-3-small |
| `embedding_dimension` | 嵌入维度 | 1536 |
| `enable_persistence` | 启用持久化 | false |
| `persistence_path` | 持久化路径 | ./data/rag_store |
| `max_context_tokens` | 最大上下文Token | 4000 |

### 生产级特性

| 特性 | 描述 |
|------|------|
| **混合检索** | 向量 + BM25 结合，RRF 融合 |
| **查询扩展** | LLM 驱动的查询变体生成 |
| **多种切分策略** | 5种文档切分方式 |
| **重排序** | 关键词、MMR、Cross-encoder |
| **结果缓存** | LRU 缓存减少重复查询 |
| **嵌入缓存** | 减少 API 调用 |
| **持久化** | 向量存储和索引持久化 |
| **批量操作** | 高效批量索引和嵌入 |
| **重试机制** | 嵌入 API 重试 |
| **记忆集成** | 自动保存查询上下文 |
| **监控集成** | 追踪和指标记录 |
| **健康检查** | 实时监控系统状态 |

```mermaid
sequenceDiagram
    participant Client
    participant RAGEngine
    participant QueryExpander
    participant HybridRetriever
    participant VectorStore
    participant BM25Index
    participant Reranker
    participant Generator
    participant Cache
    
    Client->>RAGEngine: query(query)
    RAGEngine->>Cache: 检查缓存
    alt 缓存命中
        Cache-->>Client: 缓存响应
    else 缓存未命中
        RAGEngine->>QueryExpander: expand(query)
        QueryExpander-->>RAGEngine: [query, variant1, variant2]
        
        loop 每个查询变体
            RAGEngine->>HybridRetriever: search(query)
            HybridRetriever->>VectorStore: vector_search()
            HybridRetriever->>BM25Index: bm25_search()
            HybridRetriever->>HybridRetriever: RRF融合
            HybridRetriever-->>RAGEngine: 检索结果
        end
        
        RAGEngine->>Reranker: rerank(results)
        Reranker-->>RAGEngine: 重排序结果
        
        RAGEngine->>RAGEngine: build_context()
        
        opt 启用生成
            RAGEngine->>Generator: generate(query, context)
            Generator-->>RAGEngine: 答案
        end
        
        RAGEngine->>Cache: 缓存响应
        RAGEngine-->>Client: RAGResponse
    end
```

```mermaid
flowchart LR
    subgraph Input["输入"]
        Q[查询]
        D[文档]
    end
    
    subgraph Processing["处理"]
        QE[查询扩展]
        TS[文本切分]
        EM[嵌入生成]
    end
    
    subgraph Storage["存储"]
        VS[向量存储]
        BI[BM25索引]
        DC[文档缓存]
    end
    
    subgraph Retrieval["检索"]
        VR[向量检索]
        BR[BM25检索]
        RRF[RRF融合]
        RR[重排序]
    end
    
    subgraph Output["输出"]
        CTX[上下文]
        ANS[答案]
    end
    
    Q --> QE --> VR
    QE --> BR
    D --> TS --> EM --> VS
    TS --> BI
    D --> DC
    
    VR --> RRF
    BR --> RRF
    RRF --> RR
    RR --> CTX --> ANS
```

## 模型路由器 (Model Router)

本项目实现了生产级的模型路由器，支持多种路由策略、智能负载均衡、熔断器模式和动态模型评分。

### 架构概览

```mermaid
flowchart TB
    subgraph Router["模型路由器"]
        Config[RouterConfig]
        Strategy[路由策略]
        Monitor[监控]
    end
    
    subgraph Models["模型池"]
        M1[GPT-4]
        M2[Claude-3]
        M3[Kimi]
        M4[其他模型]
    end
    
    subgraph Selection["选择机制"]
        Score[模型评分]
        Hash[一致性哈希]
        Load[负载均衡]
    end
    
    subgraph Resilience["弹性机制"]
        CB[熔断器]
        Retry[重试]
        Fallback[降级]
        Health[健康检查]
    end
    
    Request[请求] --> Router
    Router --> Strategy
    Strategy --> Selection
    Selection --> Score
    Selection --> Hash
    Selection --> Load
    
    Score --> Models
    Hash --> Models
    Load --> Models
    
    Models --> CB
    CB --> Retry
    Retry --> Fallback
    
    Health --> Models
    Models --> Response[响应]
```

### 路由策略

| 策略 | 说明 | 适用场景 |
|------|------|----------|
| `RANDOM` | 随机选择 | 简单负载均衡 |
| `ROUND_ROBIN` | 轮询 | 均匀分配 |
| `WEIGHTED` | 加权随机 | 考虑权重和成功率 |
| `LATENCY` | 最低延迟 | 性能敏感 |
| `COST` | 最低成本 | 成本敏感 |
| `CAPABILITY` | 能力匹配 | 功能需求 |
| `ADAPTIVE` | 自适应 | 综合评分（推荐） |
| `LEAST_CONNECTIONS` | 最少连接 | 避免过载 |
| `PRIORITY` | 优先级 | 主备模式 |
| `HASH` | 一致性哈希 | 会话亲和 |

### 基础使用

```python
from agent.router import (
    ModelRouter, RouterConfig, ModelConfig,
    RoutingStrategy, ModelStatus,
    get_model_router, init_model_router,
    register_model, select_model, execute_with_model
)

# 方式1: 使用全局路由器
router = get_model_router()

# 方式2: 自定义配置
config = RouterConfig(
    default_strategy="adaptive",
    enable_circuit_breaker=True,
    enable_health_check=True,
    max_retries=3,
    enable_scoring=True,
    score_latency_weight=0.3,
    score_success_weight=0.4,
    score_cost_weight=0.2,
    score_load_weight=0.1
)
router = init_model_router(config=config)

# 注册模型
router.register_model(ModelConfig(
    model_id="gpt-4-turbo",
    provider="openai",
    model_name="gpt-4-turbo-preview",
    weight=1.0,
    max_tokens=128000,
    timeout=60.0,
    input_cost=0.01,
    output_cost=0.03,
    capabilities=["chat", "function_calling", "vision"],
    rate_limit=100,
    concurrent_limit=10,
    priority=1
))

# 或使用便捷函数
register_model(
    model_id="claude-3-opus",
    provider="anthropic",
    model_name="claude-3-opus-20240229",
    weight=1.0,
    capabilities=["chat", "reasoning"]
)
```

### 模型选择

```python
# 选择模型
result = await router.select_model(
    strategy=RoutingStrategy.ADAPTIVE,
    required_capabilities=["chat", "function_calling"],
    prefer_provider="openai",
    min_score=0.5
)

if result:
    print(f"选中模型: {result.model.model_id}")
    print(f"策略: {result.strategy_used.value}")
    print(f"原因: {result.selection_reason}")
    print(f"评分: {result.score:.3f}")
    print(f"备选: {result.alternatives}")

# 一致性哈希（会话亲和）
result = await router.select_model(
    strategy=RoutingStrategy.HASH,
    hash_key="user_session_123"
)

# 标签过滤
result = await router.select_model(
    tags=["fast", "cheap"]
)
```

### 执行与降级

```python
# 定义执行函数
async def call_model(model, messages):
    """调用模型"""
    # 根据 provider 选择客户端
    if model.provider == "openai":
        return await openai_client.chat(model=model.model_name, messages=messages)
    elif model.provider == "anthropic":
        return await anthropic_client.chat(model=model.model_name, messages=messages)
    # ...

# 自动故障转移执行
result = await router.execute_with_model(
    call_model,
    messages=[{"role": "user", "content": "Hello"}],
    strategy=RoutingStrategy.ADAPTIVE,
    max_retries=3,
    retry_delay=1.0,
    timeout=30.0,
    on_retry=lambda count, err, model_id: print(f"Retry {count} for {model_id}: {err}"),
    on_fallback=lambda from_id, to_id: print(f"Fallback: {from_id} -> {to_id}")
)

# 使用上下文管理器
async with router.acquire_model(strategy=RoutingStrategy.LATENCY) as model:
    result = await call_model(model, messages)
```

### 熔断器

```python
# 获取熔断器状态
breaker = router.get_circuit_breaker("gpt-4-turbo")
print(f"状态: {breaker.state.value}")
print(f"失败计数: {breaker.failure_count}")

# 强制打开/关闭
breaker.force_open()   # 强制熔断
breaker.force_close()  # 强制恢复

# 重置熔断器
router.reset_circuit_breaker("gpt-4-turbo")
router.reset_all_circuit_breakers()

# 熔断器统计
stats = breaker.get_stats()
print(f"打开次数: {stats['total_open_count']}")
print(f"状态持续时间: {stats['state_durations']}")
```

### 模型评分

```python
# 模型评分基于多个因素：
# - 延迟 (latency_weight=0.3)
# - 成功率 (success_weight=0.4)
# - 成本 (cost_weight=0.2)
# - 负载 (load_weight=0.1)

model = router.get_model("gpt-4-turbo")
score = model.calculate_score(
    latency_weight=0.3,
    success_weight=0.4,
    cost_weight=0.2,
    load_weight=0.1,
    current_load=5
)
print(f"综合评分: {score:.3f}")

# 查看详细指标
print(f"滑动窗口延迟: {model.window_avg_latency:.3f}s")
print(f"滑动窗口成功率: {model.window_success_rate:.2%}")
print(f"每分钟请求数: {model.requests_per_minute:.1f}")
```

### 预定义模型

```python
from agent.router import (
    create_openai_models,
    create_anthropic_models,
    create_kimi_models,
    setup_default_models
)

# 注册所有 OpenAI 模型
for model in create_openai_models():
    router.register_model(model)

# 或一次性设置所有默认模型
setup_default_models()
```

### 健康检查与统计

```python
# 启动路由器（启用健康检查）
await router.start()

# 健康检查
health = await router.health_check()
print(f"状态: {health['status']}")  # healthy / degraded / unhealthy
print(f"问题: {health['issues']}")
print(f"模型: {health['models']}")
print(f"熔断器: {health['circuit_breakers']}")

# 获取统计
stats = router.get_stats()
print(f"总路由数: {stats['total_routes']}")
print(f"成功率: {stats['success_rate']:.2%}")
print(f"策略使用: {stats['strategy_usage']}")

# 获取模型指标
metrics = router.get_model_metrics("gpt-4-turbo")
print(f"总请求: {metrics.total_requests}")
print(f"成功率: {metrics.success_rate:.2%}")
print(f"平均延迟: {metrics.avg_latency:.3f}s")
print(f"当前负载: {metrics.current_load}")
print(f"评分: {metrics.score:.3f}")

# 所有模型指标
all_metrics = router.get_all_metrics()
for m in all_metrics:
    print(f"{m.model_id}: score={m.score:.3f}, success={m.success_rate:.2%}")

# 停止路由器
await router.stop()
```

### 配置选项

| 配置项 | 描述 | 默认值 |
|--------|------|--------|
| `default_strategy` | 默认路由策略 | weighted |
| `enable_circuit_breaker` | 启用熔断器 | true |
| `enable_health_check` | 启用健康检查 | true |
| `circuit_breaker_threshold` | 熔断阈值 | 5 |
| `circuit_breaker_recovery_timeout` | 熔断恢复时间（秒） | 30.0 |
| `max_retries` | 最大重试次数 | 3 |
| `retry_delay` | 重试延迟（秒） | 1.0 |
| `health_check_interval` | 健康检查间隔（秒） | 30.0 |
| `unhealthy_threshold` | 不健康阈值 | 3 |
| `enable_scoring` | 启用模型评分 | true |
| `score_latency_weight` | 延迟权重 | 0.3 |
| `score_success_weight` | 成功率权重 | 0.4 |
| `score_cost_weight` | 成本权重 | 0.2 |
| `score_load_weight` | 负载权重 | 0.1 |
| `enable_persistence` | 启用持久化 | false |
| `persistence_path` | 持久化路径 | ./data/router_state.json |

### 生产级特性

| 特性 | 描述 |
|------|------|
| **多策略路由** | 10种路由策略适应不同场景 |
| **动态评分** | 综合延迟、成功率、成本、负载 |
| **一致性哈希** | 会话亲和、缓存友好 |
| **熔断器** | 防止级联故障、自动恢复 |
| **健康检查** | 主动检测模型状态 |
| **滑动窗口统计** | 更准确的实时指标 |
| **自动故障转移** | 透明的模型切换 |
| **重试机制** | 指数退避、可配置 |
| **负载均衡** | 并发限制、速率限制 |
| **持久化** | 状态和统计持久化 |
| **监控集成** | 追踪和指标记录 |

```mermaid
stateDiagram-v2
    [*] --> Closed: 初始化
    
    Closed --> Open: 失败次数 >= 阈值
    Open --> HalfOpen: 恢复超时后
    HalfOpen --> Closed: 连续成功 >= 阈值
    HalfOpen --> Open: 任何失败
    
    note right of Closed: 正常请求
    note right of Open: 快速失败
    note right of HalfOpen: 探测恢复
```

```mermaid
sequenceDiagram
    participant Client
    participant Router
    participant Strategy
    participant CircuitBreaker
    participant Model
    
    Client->>Router: execute_with_model()
    Router->>Strategy: select_model()
    Strategy->>Strategy: 计算评分
    Strategy->>Strategy: 过滤可用模型
    Strategy-->>Router: RouteResult
    
    Router->>CircuitBreaker: can_execute?
    alt 熔断器关闭
        CircuitBreaker-->>Router: true
        Router->>Model: 执行请求
        alt 成功
            Model-->>Router: 结果
            Router->>CircuitBreaker: record_success
            Router-->>Client: 返回结果
        else 失败
            Model-->>Router: 错误
            Router->>CircuitBreaker: record_failure
            alt 可重试
                Router->>Router: 重试（指数退避）
            else 需要降级
                Router->>Strategy: 选择备用模型
                Router->>Model: 降级执行
            end
        end
    else 熔断器打开
        CircuitBreaker-->>Router: false
        Router->>Strategy: 选择其他模型
    end
```

## 工作流引擎 (Workflow Engine)

本项目实现了生产级的工作流引擎，支持多种步骤类型、触发器、人机协作和持久化。

### 架构概览

```mermaid
flowchart TB
    subgraph Engine["工作流引擎"]
        Config[WorkflowConfig]
        Executor[StepExecutor]
        Monitor[监控]
        HumanLoop[人机协作]
    end
    
    subgraph Triggers["触发器"]
        Manual[手动]
        Webhook[Webhook]
        Schedule[定时]
        Event[事件]
    end
    
    subgraph Steps["步骤类型"]
        Skill[技能调用]
        Agent[智能体]
        Approval[人工审批]
        Condition[条件分支]
        Parallel[并行执行]
        Loop[循环]
        SubWF[子工作流]
        Transform[数据转换]
        Notify[通知]
    end
    
    subgraph Execution["执行"]
        Context[上下文]
        Retry[重试机制]
        Fallback[降级]
        Persist[持久化]
    end
    
    Triggers --> Engine
    Engine --> Executor
    Executor --> Steps
    Steps --> Execution
    
    HumanLoop --> Approval
    Monitor --> Execution
```

### 步骤类型

| 类型 | 说明 | 适用场景 |
|------|------|----------|
| `SKILL` | 技能调用 | 调用注册的技能 |
| `AGENT` | 智能体调用 | 复杂推理任务 |
| `CONDITION` | 条件分支 | 流程控制 |
| `PARALLEL` | 并行执行 | 批量处理 |
| `LOOP` | 循环执行 | 迭代处理 |
| `APPROVAL` | 人工审批 | 敏感操作确认 |
| `WEBHOOK` | Webhook 调用 | 外部系统集成 |
| `DELAY` | 延迟等待 | 定时任务 |
| `SUB_WORKFLOW` | 子工作流 | 工作流嵌套 |
| `TRANSFORM` | 数据转换 | 数据处理 |
| `NOTIFICATION` | 通知发送 | 告警通知 |
| `CHECKPOINT` | 检查点 | 状态保存 |

### 触发器类型

| 类型 | 说明 |
|------|------|
| `MANUAL` | 手动触发 |
| `WEBHOOK` | Webhook 触发 |
| `SCHEDULE` | 定时触发 |
| `INTERVAL` | 固定间隔触发 |
| `EVENT` | 事件触发 |
| `CRON` | Cron 表达式触发 |

### 基础使用

```python
from agent.workflow import (
    WorkflowEngine, WorkflowConfig, WorkflowDefinition,
    WorkflowBuilder, workflow,
    get_workflow_engine, init_workflow_engine,
    register_workflow, execute_workflow
)

# 方式1: 使用全局引擎
engine = get_workflow_engine()

# 方式2: 自定义配置
config = WorkflowConfig(
    default_timeout=60.0,
    max_retries=3,
    enable_persistence=True,
    persistence_path="./data/workflows",
    enable_human_loop=True,
    enable_memory=True
)
engine = init_workflow_engine(config=config)

# 启动引擎
await engine.start()
```

### 从 YAML 定义工作流

```yaml
# workflow.yaml
workflow:
  id: data_process
  name: 数据处理工作流
  version: "1.0"
  description: 提取、转换、加载数据
  tags: [data, etl]
  
  triggers:
    - type: manual
    - type: webhook
      path: /api/workflow/trigger
    - type: interval
      interval: 3600  # 每小时
  
  variables:
    max_records: 1000
    output_format: json
  
  steps:
    - id: extract
      type: skill
      skill: data_extraction
      input:
        source: "{{ trigger.source }}"
        limit: "{{ variables.max_records }}"
      timeout: 300
      retry: 3
      on_error: retry
    
    - id: validate
      type: skill
      skill: data_validation
      input:
        data: "{{ steps.extract.result }}"
    
    - id: check_valid
      type: condition
      conditions:
        - if: "{{ steps.validate.result.valid }} == true"
          goto: transform
        - else: true
          goto: handle_error
    
    - id: transform
      type: skill
      skill: data_transform
      input:
        data: "{{ steps.validate.result.data }}"
        format: "{{ variables.output_format }}"
    
    - id: approve
      type: approval
      title: 确认数据加载
      approvers: [admin, data_team]
      timeout: 3600
    
    - id: load
      type: skill
      skill: data_loading
      requires_approval: true
    
    - id: notify
      type: notification
      message: "数据处理完成"
      type: webhook
      url: "https://example.com/notify"
    
    - id: handle_error
      type: notification
      message: "数据验证失败"
```

```python
# 从 YAML 注册
workflow_id = engine.register_workflow_from_file("workflow.yaml")

# 或直接从字符串
workflow_id = engine.register_workflow_from_yaml(yaml_content)
```

### 使用构建器

```python
from agent.workflow import workflow, StepType, TriggerType, NotificationType

# 使用流式 API 构建工作流
wf = (
    workflow("my_workflow", "我的工作流")
    .version("1.0")
    .description("示例工作流")
    .tags("example", "demo")
    .category("automation")
    .variables(max_items=100, timeout=60)
    
    # 添加触发器
    .add_manual_trigger()
    .add_webhook_trigger("/api/trigger")
    .add_interval_trigger(3600)  # 每小时
    
    # 添加步骤
    .add_skill_step(
        "extract", 
        skill_id="data_extraction",
        input_mapping={"source": "{{ trigger.source }}"},
        timeout=300,
        retry_count=3,
        on_error="retry"
    )
    .add_skill_step("validate", "data_validation")
    .add_condition_step("check", [
        {"if": "{{ steps.validate.result.valid }}", "goto": "process"},
        {"else": True, "goto": "error_handler"}
    ])
    .add_skill_step("process", "data_processing")
    .add_approval_step(
        "approve",
        title="确认操作",
        approvers=["admin"],
        timeout=3600
    )
    .add_notification_step("notify", "处理完成", NotificationType.WEBHOOK, "https://example.com")
    .add_skill_step("error_handler", "error_notification")
    
    .build()
)

# 注册工作流
engine.register_workflow(wf)

# 或一步完成
workflow_id = (
    workflow("quick_wf", "快速工作流")
    .add_manual_trigger()
    .add_skill_step("step1", "skill_a")
    .add_skill_step("step2", "skill_b")
    .build_and_register()
)
```

### 执行工作流

```python
# 启动执行
execution = await engine.execute(
    workflow_id="my_workflow",
    trigger_data={"source": "database", "table": "users"},
    variables={"max_items": 500},
    user_id="user_123",
    tenant_id="tenant_a",
    wait=False  # 异步执行
)

print(f"执行ID: {execution.execution_id}")
print(f"状态: {execution.status.value}")

# 等待完成
execution = await engine.execute(
    workflow_id="my_workflow",
    trigger_data={"source": "api"},
    wait=True  # 同步等待
)

print(f"最终状态: {execution.status.value}")
print(f"执行时间: {execution.execution_time:.2f}s")
print(f"结果: {execution.context.get('steps')}")
```

### 执行管理

```python
# 获取执行状态
execution = engine.get_execution(execution_id)
print(f"进度: {execution.progress:.1%}")
print(f"当前步骤: {execution.current_step}")

# 列出执行
executions = engine.list_executions(
    workflow_id="my_workflow",
    status=WorkflowStatus.RUNNING,
    limit=10
)

# 暂停执行
await engine.pause(execution_id)

# 恢复执行
await engine.resume(execution_id, input_data={"continue": True})

# 取消执行
await engine.cancel(execution_id)

# 重试失败的执行
new_execution = await engine.retry(execution_id)
```

### 回调和事件

```python
# 注册回调
def on_workflow_start(execution):
    print(f"工作流启动: {execution.execution_id}")

def on_workflow_complete(execution):
    print(f"工作流完成: {execution.status.value}")

def on_workflow_error(execution, error):
    print(f"工作流错误: {error}")

engine.on_workflow_start(on_workflow_start)
engine.on_workflow_complete(on_workflow_complete)
engine.on_workflow_error(on_workflow_error)

# 事件系统
def handle_data_ready(event):
    print(f"数据就绪: {event['data']}")

engine.register_event_handler("data_ready", handle_data_ready)

# 发送事件（触发相关工作流）
await engine.emit_event("data_ready", {"table": "users", "count": 100})
```

### 健康检查与统计

```python
# 获取统计
stats = engine.get_stats()
print(f"工作流数: {stats['workflows']}")
print(f"执行数: {stats['executions']}")
print(f"按状态: {stats['by_status']}")
print(f"工作流统计: {stats['workflow_stats']}")

# 健康检查
health = await engine.health_check()
print(f"状态: {health['status']}")
print(f"问题: {health['issues']}")
print(f"活跃执行: {health['active_executions']}")

# 停止引擎
await engine.stop()
```

### 配置选项

| 配置项 | 描述 | 默认值 |
|--------|------|--------|
| `default_timeout` | 默认步骤超时（秒） | 60.0 |
| `max_retries` | 最大重试次数 | 3 |
| `retry_delay` | 重试延迟（秒） | 1.0 |
| `max_concurrent_executions` | 最大并发执行数 | 100 |
| `max_concurrent_steps` | 最大并发步骤数 | 10 |
| `enable_persistence` | 启用持久化 | false |
| `persistence_path` | 持久化路径 | ./data/workflows |
| `enable_human_loop` | 启用人机协作 | true |
| `default_approval_timeout` | 默认审批超时（秒） | 3600.0 |
| `enable_memory` | 启用记忆系统 | true |
| `enable_scheduler` | 启用调度器 | false |
| `enable_events` | 启用事件系统 | true |
| `event_queue_size` | 事件队列大小 | 1000 |

### 生产级特性

| 特性 | 描述 |
|------|------|
| **多种步骤类型** | 12种步骤类型满足不同需求 |
| **灵活触发** | 手动、Webhook、定时、事件触发 |
| **人机协作** | 集成审批、确认流程 |
| **条件分支** | 灵活的流程控制 |
| **并行执行** | 高效的批量处理 |
| **子工作流** | 工作流嵌套和复用 |
| **重试机制** | 指数退避重试 |
| **降级策略** | 步骤失败降级处理 |
| **持久化** | 工作流和执行状态持久化 |
| **监控集成** | 追踪和指标记录 |
| **事件系统** | 解耦的事件驱动架构 |

```mermaid
stateDiagram-v2
    [*] --> PENDING: 创建
    PENDING --> RUNNING: 开始执行
    RUNNING --> WAITING: 等待审批/输入
    WAITING --> RUNNING: 恢复
    RUNNING --> COMPLETED: 成功完成
    RUNNING --> FAILED: 执行失败
    RUNNING --> TIMEOUT: 超时
    RUNNING --> PAUSED: 暂停
    PAUSED --> RUNNING: 恢复
    RUNNING --> CANCELLED: 取消
    WAITING --> CANCELLED: 取消
    PAUSED --> CANCELLED: 取消
```

```mermaid
sequenceDiagram
    participant Client
    participant Engine
    participant Executor
    participant Skill
    participant HumanLoop
    participant Webhook
    
    Client->>Engine: execute(workflow_id)
    Engine->>Engine: 创建执行实例
    Engine->>Engine: 触发 on_start 回调
    
    loop 每个步骤
        Engine->>Executor: execute_step()
        
        alt 技能步骤
            Executor->>Skill: 调用技能
            Skill-->>Executor: 结果
        else 审批步骤
            Executor->>HumanLoop: request_approval()
            HumanLoop-->>Executor: 审批结果
        else 条件步骤
            Executor->>Executor: evaluate_condition()
            Executor-->>Engine: goto 目标步骤
        else Webhook步骤
            Executor->>Webhook: POST请求
            Webhook-->>Executor: 响应
        end
        
        alt 成功
            Executor-->>Engine: 更新上下文
        else 失败且可重试
            Executor->>Executor: 指数退避重试
        else 失败且有降级
            Executor->>Executor: 执行降级步骤
        end
    end
    
    Engine->>Engine: 触发 on_complete 回调
    Engine-->>Client: 执行结果
```

## 架构说明

```
┌─────────────────┐     ┌─────────────────┐
│   MCP Client    │────▶│   MCP Server    │
│ (Cursor/VSCode/ │◀────│                 │
│  Claude/Zed)    │     └────────┬────────┘
└─────────────────┘              │
                    ┌────────────┼────────────┐
                    │            │            │
              ┌─────▼─────┐ ┌────▼────┐ ┌─────▼─────┐
              │   Tools   │ │ Prompts │ │ Resources │
              │ Registry  │ │         │ │           │
              └─────┬─────┘ └─────────┘ └───────────┘
                    │
        ┌───────────┼───────────┐
        │           │           │
  ┌─────▼─────┐ ┌───▼───┐ ┌─────▼─────┐
  │  Agent    │ │ Kimi  │ │  Custom   │
  │  Client   │ │Client │ │  Tools    │
  └─────┬─────┘ └───┬───┘ └───────────┘
        │           │
   ┌────┴────┐      │
   │         │      │
┌──▼───┐ ┌───▼────┐ │
│OpenAI│ │Anthropic │
│ API  │ │  API   │ │
└──────┘ └────────┘ │
                    │
              ┌─────▼─────┐
              │ Kimi CLI  │
              │(Agent SDK)│
              └───────────┘
```

## 配置管理 (Config Management)

本项目实现了生产级的统一配置管理模块，支持多环境、配置验证、热重载和加密。

### 配置来源

| 来源 | 优先级 | 说明 |
|------|--------|------|
| 环境变量 | 最高 | 通过 `.env` 文件或系统环境变量 |
| 配置文件 | 中 | YAML 或 JSON 格式 |
| 默认值 | 最低 | 代码中定义的默认配置 |

### 基础使用

```python
from common.config import (
    get_config, get_config_manager, reload_config,
    load_config_from_file, watch_config_file,
    on_config_change, validate_config,
    AppConfig, Environment
)

# 获取配置
config = get_config()

# 访问配置
print(f"环境: {config.environment.value}")
print(f"服务器: {config.server.host}:{config.server.port}")
print(f"OpenAI 模型: {config.openai.model}")
print(f"是否启用调试: {config.server.debug}")

# 嵌套访问
timeout = config.get_nested("agent.default_timeout", 60.0)
```

### 配置文件

```yaml
# config.yaml
environment: production
app_name: my-agent-server
version: "1.0.0"

server:
  host: "0.0.0.0"
  port: 8080
  log_level: INFO
  debug: false
  workers: 4
  max_connections: 1000

openai:
  api_key: "${OPENAI_API_KEY}"  # 可引用环境变量
  model: gpt-4o
  max_tokens: 4096
  temperature: 0.7

agent:
  max_iterations: 10
  enable_memory: true
  enable_planning: true

memory:
  enable_persistence: true
  persistence_path: ./data/memory

monitoring:
  enable_metrics: true
  enable_tracing: true
  enable_audit: true

security:
  enable_encryption: true
  enable_guardrails: true
```

```python
# 从文件加载
load_config_from_file("config.yaml")

# 或创建时指定
config = AppConfig.from_file("config.yaml")
```

### 配置管理器

```python
from common.config import get_config_manager, ConfigChangeEvent

manager = get_config_manager()

# 获取当前配置
config = manager.config

# 重新加载
config = manager.reload(source="env")  # 从环境变量
config = manager.reload(source="file")  # 从文件

# 设置新配置
new_config = AppConfig.from_env()
manager.set_config(new_config)
```

### 配置热重载

```python
# 监视配置文件变更
watch_config_file("config.yaml", interval=5.0)

# 注册变更监听器
def on_change(event: ConfigChangeEvent):
    print(f"配置变更: {event.key}")
    print(f"旧值: {event.old_value}")
    print(f"新值: {event.new_value}")
    print(f"来源: {event.source}")

on_config_change(on_change)

# 停止监视
manager = get_config_manager()
manager.stop_watching()
```

### 多环境支持

```python
from common.config import Environment, get_environment_config

# 按环境加载配置
config = AppConfig.from_env(environment=Environment.PRODUCTION)

# 获取环境特定默认值
prod_defaults = get_environment_config(Environment.PRODUCTION)
# {"server.debug": False, "security.enable_encryption": True, ...}

# 检查环境
manager = get_config_manager()
if manager.is_production():
    print("生产环境")
if manager.is_debug():
    print("调试模式")
```

### 配置验证

```python
# 验证配置
issues = validate_config()
if issues:
    print("配置问题:")
    for issue in issues:
        print(f"  - {issue}")

# 验证示例输出:
# - No LLM provider configured (OpenAI or Anthropic)
# - Debug mode should be disabled in production
# - Encryption should be enabled in production
```

### 敏感配置加密

```python
manager = get_config_manager()

# 设置加密密钥
manager.set_encryption_key("your-secret-key-at-least-32-chars")

# 加密敏感值
encrypted = manager.encrypt_value("sk-api-key-xxxxx")

# 解密
decrypted = manager.decrypt_value(encrypted)
```

### 导出配置

```python
config = get_config()

# 转换为字典
config_dict = config.to_dict()

# 转换为 JSON
config_json = config.to_json(indent=2)

# 转换为 YAML
config_yaml = config.to_yaml()

# 保存到文件
config.save_to_file("config_backup.yaml")

# 创建配置模板
from common.config import create_config_template
create_config_template("config.template.yaml")
```

### 配置模块

| 模块 | 说明 | 环境变量前缀 |
|------|------|-------------|
| `server` | 服务器配置 | `MCP_SERVER_*` |
| `openai` | OpenAI 配置 | `OPENAI_*` |
| `anthropic` | Anthropic 配置 | `ANTHROPIC_*` |
| `kimi` | Kimi 配置 | `KIMI_*` |
| `agent` | 智能体配置 | `AGENT_*` |
| `skills` | 技能配置 | `SKILLS_*` |
| `memory` | 记忆系统配置 | `MEMORY_*` |
| `router` | 模型路由器配置 | `ROUTER_*` |
| `workflow` | 工作流配置 | `WORKFLOW_*` |
| `orchestrator` | 编排引擎配置 | `ORCHESTRATOR_*` |
| `planner` | 规划模块配置 | `PLANNER_*` |
| `rag` | RAG 配置 | `RAG_*` |
| `human_loop` | 人机协作配置 | `HUMAN_LOOP_*` |
| `multi_agent` | 多智能体配置 | `MULTI_AGENT_*` |
| `monitoring` | 监控配置 | `MONITORING_*` |
| `security` | 安全配置 | `SECURITY_*` |

### 完整环境变量示例

```bash
# .env 文件示例

# 环境
APP_ENVIRONMENT=production
APP_NAME=my-agent-server
APP_VERSION=1.0.0

# 服务器
MCP_SERVER_HOST=0.0.0.0
MCP_SERVER_PORT=8080
LOG_LEVEL=INFO
DEBUG=false
SERVER_WORKERS=4

# OpenAI
OPENAI_API_KEY=sk-xxxxx
OPENAI_MODEL=gpt-4o
OPENAI_MAX_TOKENS=4096
OPENAI_TEMPERATURE=0.7

# Anthropic
ANTHROPIC_API_KEY=sk-ant-xxxxx
ANTHROPIC_MODEL=claude-sonnet-4-20250514

# Kimi
KIMI_CLI_PATH=kimi
KIMI_TIMEOUT=300
KIMI_ENABLE_CACHE=true
KIMI_CIRCUIT_FAILURE_THRESHOLD=5

# 智能体
AGENT_MAX_ITERATIONS=10
AGENT_ENABLE_MEMORY=true
AGENT_ENABLE_PLANNING=true

# 记忆系统
MEMORY_ENABLE_PERSISTENCE=true
MEMORY_PERSISTENCE_PATH=./data/memory
MEMORY_WORKING_CAPACITY=20

# 路由器
ROUTER_DEFAULT_STRATEGY=adaptive
ROUTER_ENABLE_SCORING=true

# 工作流
WORKFLOW_ENABLE_PERSISTENCE=true
WORKFLOW_ENABLE_HUMAN_LOOP=true

# RAG
RAG_CHUNK_SIZE=500
RAG_ENABLE_HYBRID=true
RAG_ENABLE_CACHE=true

# 监控
MONITORING_ENABLE_METRICS=true
MONITORING_ENABLE_TRACING=true

# 安全
SECURITY_ENABLE_ENCRYPTION=true
SECURITY_ENCRYPTION_KEY=your-32-character-secret-key-here
SECURITY_ENABLE_GUARDRAILS=true
```

### 生产级特性

| 特性 | 描述 |
|------|------|
| **多来源配置** | 环境变量、配置文件、API |
| **多环境支持** | development, staging, production, testing |
| **配置验证** | 自动验证必需配置和值范围 |
| **热重载** | 文件变更自动重载 |
| **变更通知** | 配置变更事件监听 |
| **敏感值加密** | 支持加密存储敏感配置 |
| **类型安全** | Pydantic 模型验证 |
| **嵌套访问** | 支持 `a.b.c` 格式访问 |
| **导出功能** | 导出为 JSON/YAML |

## License

MIT License
