# 环境变量配置示例

复制以下内容到项目根目录的 `.env` 文件：

```env
# ===========================================
# MCP Agent Server 环境变量配置
# ===========================================

# -------------------------------------------
# 服务器配置
# -------------------------------------------
MCP_SERVER_HOST=localhost
MCP_SERVER_PORT=8080
LOG_LEVEL=INFO
DEBUG=false

# -------------------------------------------
# OpenAI 配置
# -------------------------------------------
OPENAI_API_KEY=your-openai-api-key-here
OPENAI_MODEL=gpt-4o
OPENAI_BASE_URL=
OPENAI_MAX_TOKENS=4096
OPENAI_TEMPERATURE=0.7

# -------------------------------------------
# Anthropic 配置
# -------------------------------------------
ANTHROPIC_API_KEY=your-anthropic-api-key-here
ANTHROPIC_MODEL=claude-sonnet-4-20250514
ANTHROPIC_MAX_TOKENS=4096

# -------------------------------------------
# Kimi Agent SDK 配置
# -------------------------------------------
# 基础配置
KIMI_CLI_PATH=kimi
KIMI_WORKING_DIR=
KIMI_DEBUG=false
KIMI_TIMEOUT=300

# 重试配置
KIMI_MAX_RETRIES=3
KIMI_INITIAL_RETRY_DELAY=1.0
KIMI_MAX_RETRY_DELAY=30.0
KIMI_RETRY_MULTIPLIER=2.0

# 速率限制
KIMI_REQUESTS_PER_MINUTE=60

# 缓存配置
KIMI_ENABLE_CACHE=true
KIMI_CACHE_TTL=3600
KIMI_CACHE_MAX_SIZE=500

# 熔断器配置
KIMI_CIRCUIT_FAILURE_THRESHOLD=5
KIMI_CIRCUIT_SUCCESS_THRESHOLD=3
KIMI_CIRCUIT_TIMEOUT=60.0

# 监控配置
KIMI_ENABLE_MONITORING=true

# -------------------------------------------
# Agent 配置
# -------------------------------------------
AGENT_MAX_ITERATIONS=10
AGENT_DEFAULT_TIMEOUT=60.0
AGENT_ENABLE_MEMORY=true
AGENT_ENABLE_PLANNING=true
AGENT_ENABLE_REFLECTION=false

# -------------------------------------------
# Skills 服务配置
# -------------------------------------------
SKILLS_ENABLE_BUILTIN=true
SKILLS_MAX_CONCURRENT=100
SKILLS_DEFAULT_TIMEOUT=30.0
SKILLS_ENABLE_RETRY=true
SKILLS_MAX_RETRIES=3

# -------------------------------------------
# Memory 记忆系统配置
# -------------------------------------------
# 工作记忆
MEMORY_WORKING_CAPACITY=20
MEMORY_WORKING_TTL=3600

# 情景记忆
MEMORY_MAX_CONVERSATIONS=100
MEMORY_MAX_MESSAGES=100
MEMORY_CONVERSATION_TTL_DAYS=30

# 语义记忆
MEMORY_SIMILARITY_THRESHOLD=0.7
MEMORY_SEMANTIC_MAX_ITEMS=10000

# 持久化
MEMORY_ENABLE_PERSISTENCE=false
MEMORY_PERSISTENCE_PATH=./memory_store
MEMORY_AUTO_SAVE_INTERVAL=300

# 记忆整合
MEMORY_ENABLE_CONSOLIDATION=true
MEMORY_CONSOLIDATION_INTERVAL=600
MEMORY_CONSOLIDATION_THRESHOLD=10

# 监控
MEMORY_ENABLE_MONITORING=true
```
