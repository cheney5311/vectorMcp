"""
LangGraph 状态定义

复用现有 AgentCore、Memory、Planner 等模块的数据结构，
定义 LangGraph 使用的统一状态类型。

生产环境增强:
- 状态验证和完整性检查
- 状态快照和历史
- 序列化支持
- 状态合并和转换工具
- 高级模式状态（LATS、Self-Discover、Reflexion等）
"""

import copy
import json
import logging
import time
import uuid
from datetime import datetime
from typing import Annotated, Any, Callable, Dict, List, Optional, Union
from typing_extensions import TypedDict

# 复用现有模块的数据类型
from agent.core import AgentState as CoreAgentState, ReActStep, ThinkingResult
from agent.memory import MemoryItem
from agent.planner import Plan, PlanStep, PlanningStrategy
from agent.multi_agent import AgentTask, AgentMessage

logger = logging.getLogger(__name__)

# 状态版本，用于兼容性检查
STATE_VERSION = "1.0.0"


# ========== 合并函数 ==========

def add_agent_messages(left: List[AgentMessage], right: List[AgentMessage]) -> List[AgentMessage]:
    """
    智能体消息合并函数
    
    支持:
    1. 列表追加
    2. 基于 message_id 的去重
    3. 类型兼容性处理 (dict -> AgentMessage)
    
    Args:
        left: 现有消息列表
        right: 新增消息列表
        
    Returns:
        合并后的消息列表
    """
    if left is None:
        left = []
    if right is None:
        right = []
        
    # 1. 快速检查
    if not right:
        return left
        
    # 2. 构建现有消息映射 (id -> index)
    left_map = {}
    result = list(left)
    
    for i, msg in enumerate(result):
        if isinstance(msg, AgentMessage):
            msg_id = msg.message_id
        elif isinstance(msg, dict):
            msg_id = msg.get("message_id")
        else:
            msg_id = None
            
        if msg_id:
            left_map[msg_id] = i
            
    # 3. 处理新消息
    for msg in right:
        # 类型转换与检查
        if isinstance(msg, dict):
            try:
                # 尝试从字典创建 AgentMessage
                # 注意：这里假设 AgentMessage 是 dataclass，且支持解包
                # 如果 AgentMessage 有自定义 __init__ 或需要特定处理，需调整
                # 这里简单处理，如果字段不匹配可能会报错，所以加 try-except
                # 更稳健的做法是使用 inspect.signature 检查参数或依赖 to_dict/from_dict
                # 但 AgentMessage 是 dataclass，直接解包通常可行，除了类型不匹配
                
                # 为了安全，先检查是否已经是 AgentMessage 对象 (在 dict 包装下?) - 不可能
                # 检查必需字段? AgentMessage 都有默认值
                
                # 创建新实例
                # 过滤掉不在 AgentMessage.__init__ 中的字段 (如果需要)
                # 这里假设 AgentMessage 接受所有传入的 dict keys 或者足够宽容
                # 实际上 dataclass 不会自动忽略多余参数，所以最好只传已知参数
                # 但这里我们无法访问 AgentMessage 类定义细节 (运行时)，
                # 只能假设 dict 结构匹配。
                
                # 为避免 dataclass 初始化错误，我们先尝试直接追加 dict，
                # 或者如果必须是 AgentMessage 对象，则转换。
                # LangGraph 的 state 通常允许 dict，但为了类型提示 Annotated[List[AgentMessage]]...
                # 我们尽量转为对象。
                
                # 修正：直接追加 dict 也是一种策略，取决于后续如何使用。
                # 但 Annotated[List[AgentMessage]] 提示应该是对象列表。
                # 让我们尝试转换，如果失败则保留 dict。
                
                # 由于无法确切知道 AgentMessage 构造函数签名，
                # 我们这里不做激进转换，而是确保 id 存在并去重。
                # 如果 right 中的元素已经是 AgentMessage，则直接使用。
                pass 
            except Exception as e:
                logger.warning("Failed to convert dict to AgentMessage: %s", e)
        
        # 获取 ID
        if isinstance(msg, AgentMessage):
            msg_id = msg.message_id
        elif isinstance(msg, dict):
            msg_id = msg.get("message_id")
            if not msg_id:
                msg_id = str(uuid.uuid4())
                msg["message_id"] = msg_id
        else:
            logger.warning("Invalid agent message type: %s", type(msg))
            continue
            
        # 去重/更新
        if msg_id and msg_id in left_map:
            idx = left_map[msg_id]
            result[idx] = msg
        else:
            result.append(msg)
            if msg_id:
                left_map[msg_id] = len(result) - 1
                
    return result


def add_messages(left: List[dict], right: List[dict]) -> List[dict]:
    """
    消息合并函数 - 用于 LangGraph 的 Annotated 类型
    
    支持:
    1. 去重 (基于 'id' 字段)
    2. 更新 (如果有相同 'id'，右侧覆盖左侧)
    3. 限制最大消息数 (保留最近的)
    4. 自动生成ID (如果缺失)
    
    Args:
        left: 现有消息列表
        right: 新增消息列表
        
    Returns:
        合并后的消息列表
    """
    if left is None:
        left = []
    if right is None:
        right = []
    
    # 1. 快速检查 (如果是纯添加且无冲突，直接合并)
    if not right:
        return left
        
    # 2. 构建现有消息映射 (id -> (index, message))
    left_map = {}
    result = list(left)  # 浅拷贝
    
    for i, msg in enumerate(result):
        msg_id = msg.get("id")
        if msg_id:
            left_map[msg_id] = i
            
    # 3. 处理新消息
    for msg in right:
        # 确保消息是字典
        if hasattr(msg, "model_dump"):
            msg = msg.model_dump()
        elif not isinstance(msg, dict):
            # 尝试转换为 dict 或包装
            if hasattr(msg, "to_dict"):
                msg = msg.to_dict()
            elif isinstance(msg, str):
                msg = {"content": msg, "role": "user", "type": "human"}
            else:
                try:
                    msg = dict(msg)
                except (ValueError, TypeError):
                    logger.warning("Invalid message format: %s, wrapping in dict", type(msg))
                    msg = {"content": str(msg), "role": "unknown", "type": "system"}

        # 确保有 ID
        if "id" not in msg:
            msg["id"] = str(uuid.uuid4())
            
        msg_id = msg["id"]
        
        # 检查是否已存在
        if msg_id in left_map:
            # 更新现有消息
            idx = left_map[msg_id]
            result[idx] = msg
        else:
            # 添加新消息
            result.append(msg)
            left_map[msg_id] = len(result) - 1
            
    # 4. 限制最大消息数 (保留最近的)
    max_messages = 100  # 可以考虑从全局配置获取
    if len(result) > max_messages:
        result = result[-max_messages:]
    
    return result


def add_steps(left: List[ReActStep], right: List[ReActStep]) -> List[ReActStep]:
    """
    步骤合并函数
    
    支持:
    1. 列表追加
    2. 限制最大步骤数 (保留最近的)
    3. 类型检查与转换 (确保元素是 ReActStep 或兼容字典)
    
    Args:
        left: 现有步骤列表
        right: 新增步骤列表
        
    Returns:
        合并后的步骤列表
    """
    if left is None:
        left = []
    if right is None:
        right = []
    
    # 1. 快速检查
    if not right:
        return left
        
    # 2. 合并列表 (浅拷贝 left 以避免修改原列表)
    result = list(left)
    
    # 3. 处理并追加新步骤
    for step in right:
        # 确保是 ReActStep 对象或兼容字典
        if isinstance(step, ReActStep):
            result.append(step)
        elif isinstance(step, dict):
            # 尝试从字典创建 ReActStep
            try:
                # 检查必需字段，避免 ReActStep 构造函数报错
                if "action" in step and "observation" in step:
                     # ReActStep 可能是 Pydantic 模型或 dataclass
                    if hasattr(ReActStep, "model_validate"):
                        result.append(ReActStep.model_validate(step))
                    else:
                        # 假设是 dataclass 或普通类
                        result.append(ReActStep(**step))
                else:
                    # 如果不是标准 ReActStep 结构，记录警告但仍保留字典(如果类型允许)
                    # 注意：如果 annotated 类型强制要求 ReActStep，这里可能会在后续出错
                    # 但作为 reducer，我们尽量宽容
                    logger.warning("Step dict missing required fields: %s", step.keys())
                    # 尝试转换，让 Pydantic/dataclass 抛出更具体的错误，或者存为 dict
                    # 这里为了兼容性，如果转换失败则不添加
                    try:
                        if hasattr(ReActStep, "model_validate"):
                            result.append(ReActStep.model_validate(step))
                        else:
                            result.append(ReActStep(**step))
                    except Exception as e:
                        logger.warning("Failed to convert dict to ReActStep: %s", e)
                        # 如果类型注解允许 dict，可以 append(step)
                        # 但这里我们假设尽量转为 ReActStep
            except Exception as e:
                logger.warning("Error processing step: %s", e)
        else:
            logger.warning("Invalid step type: %s", type(step))

    # 4. 限制最大步骤数
    max_steps = 50
    if len(result) > max_steps:
        result = result[-max_steps:]
    
    return result


def add_thoughts(left: List[dict], right: List[dict]) -> List[dict]:
    """
    思维合并函数
    
    支持:
    1. 列表追加
    2. 类型检查 (确保是字典或兼容对象)
    3. 限制最大思维数 (保留最近的)
    4. 添加时间戳 (如果缺失)
    
    Args:
        left: 现有思维列表
        right: 新增思维列表
        
    Returns:
        合并后的思维列表
    """
    if left is None:
        left = []
    if right is None:
        right = []
    
    # 1. 快速检查
    if not right:
        return left
        
    # 2. 合并列表 (浅拷贝 left)
    result = list(left)
    
    # 3. 处理并追加新思维
    for thought in right:
        item = None
        
        # 尝试转换为字典
        if hasattr(thought, "model_dump"):
            item = thought.model_dump()
        elif hasattr(thought, "to_dict"):
            item = thought.to_dict()
        elif isinstance(thought, dict):
            item = dict(thought)
        elif isinstance(thought, str):
            item = {"content": thought, "type": "text"}
        else:
            logger.warning("Invalid thought type: %s, converting to str", type(thought))
            item = {"content": str(thought), "type": "unknown"}
            
        if item:
            # 确保有时间戳
            if "timestamp" not in item:
                item["timestamp"] = datetime.now().isoformat()
                
            # 确保有 ID (用于去重或引用)
            if "id" not in item:
                item["id"] = str(uuid.uuid4())
                
            result.append(item)
            
    # 4. 限制最大思维数
    max_thoughts = 50
    if len(result) > max_thoughts:
        result = result[-max_thoughts:]
        
    return result


def add_experiences(left: List[dict], right: List[dict]) -> List[dict]:
    """
    经验合并函数
    
    支持:
    1. 列表追加
    2. 类型检查与转换
    3. 限制最大经验数 (保留最近的)
    4. 自动补全元数据 (id, timestamp)
    5. 基于 ID 的去重/更新
    
    Args:
        left: 现有经验列表
        right: 新增经验列表
        
    Returns:
        合并后的经验列表
    """
    if left is None:
        left = []
    if right is None:
        right = []
        
    # 1. 快速检查
    if not right:
        return left
        
    # 2. 构建现有经验映射 (id -> index)
    left_map = {}
    result = list(left)
    
    for i, exp in enumerate(result):
        exp_id = exp.get("id")
        if exp_id:
            left_map[exp_id] = i
            
    # 3. 处理并追加/更新新经验
    for exp in right:
        item = None
        
        # 尝试转换为字典
        if hasattr(exp, "model_dump"):
            item = exp.model_dump()
        elif hasattr(exp, "to_dict"):
            item = exp.to_dict()
        elif isinstance(exp, dict):
            item = dict(exp)
        elif isinstance(exp, str):
            item = {"content": exp, "type": "text"}
        else:
            logger.warning("Invalid experience type: %s, converting to str", type(exp))
            item = {"content": str(exp), "type": "unknown"}
            
        if item:
            # 确保有 ID
            if "id" not in item:
                item["id"] = str(uuid.uuid4())
            
            # 确保有时间戳
            if "timestamp" not in item:
                item["timestamp"] = datetime.now().isoformat()
                
            exp_id = item["id"]
            
            if exp_id in left_map:
                # 更新
                idx = left_map[exp_id]
                result[idx] = item
            else:
                # 追加
                result.append(item)
                left_map[exp_id] = len(result) - 1
                
    # 4. 限制最大数量
    max_experiences = 50
    if len(result) > max_experiences:
        result = result[-max_experiences:]
        
    return result


def merge_dicts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    """
    字典合并函数 - 用于 LangGraph 的 Annotated 类型
    
    功能:
    1. 浅合并：右侧覆盖左侧同名键
    2. 安全处理：处理 None 输入
    3. 类型兼容：支持 Pydantic 模型或具备 to_dict 的对象
    
    Args:
        left: 基础字典
        right: 更新字典
        
    Returns:
        合并后的新字典
    """
    # 1. 初始化
    if left is None:
        left = {}
    if right is None:
        right = {}
        
    # 2. 转换 left
    if not isinstance(left, dict):
        if hasattr(left, "model_dump"):
            left = left.model_dump()
        elif hasattr(left, "to_dict"):
            left = left.to_dict()
        else:
            # 尝试转换为 dict
            try:
                left = dict(left)
            except (ValueError, TypeError):
                logger.warning("merge_dicts: 'left' expected dict-like, got %s", type(left))
                left = {}

    # 3. 转换 right
    if not isinstance(right, dict):
        if hasattr(right, "model_dump"):
            right = right.model_dump()
        elif hasattr(right, "to_dict"):
            right = right.to_dict()
        else:
            # 尝试转换为 dict
            try:
                right = dict(right)
            except (ValueError, TypeError):
                logger.warning("merge_dicts: 'right' expected dict-like, got %s", type(right))
                return left # 无法合并，返回 left

    # 4. 执行合并 (浅拷贝)
    result = left.copy()
    result.update(right)
    
    return result


def replace_value(left: Any, right: Any) -> Any:
    """
    值替换函数 - 用于 LangGraph 的 Annotated 类型
    
    功能:
    1. 值替换：如果 right 不为 None，则返回 right
    2. 保持原值：如果 right 为 None，则返回 left
    3. 类型警告：如果新旧值类型不匹配，记录警告 (辅助调试)
    
    Args:
        left: 当前值
        right: 新值
        
    Returns:
        更新后的值
    """
    if right is not None:
        # 类型检查警告 (忽略 left 为 None 的情况，因为初始值常为 None)
        if left is not None:
            # 处理数值类型的兼容性 (int 和 float 视为兼容)
            is_number_left = isinstance(left, (int, float))
            is_number_right = isinstance(right, (int, float))
            
            if not (is_number_left and is_number_right) and type(left) != type(right):
                # 检查是否为子类关系
                if not isinstance(right, type(left)) and not isinstance(left, type(right)):
                    logger.debug(
                        "replace_value: Type mismatch. "
                        "Old type: %s, New type: %s. "
                        "Value will be replaced.",
                        type(left).__name__, type(right).__name__
                    )
        
        return right
        
    return left


# ========== 状态验证 ==========

class StateValidationError(Exception):
    """
    状态验证错误
    
    生产环境增强：
    - 结构化错误信息
    - 错误上下文
    - 序列化支持
    """
    
    def __init__(
        self, 
        message: str, 
        errors: Optional[List[str]] = None,
        context: Optional[Dict[str, Any]] = None
    ):
        super().__init__(message)
        self.message = message
        self.errors = errors or []
        self.context = context or {}
        
    def __str__(self) -> str:
        base_msg = self.message
        if self.errors:
            error_details = "\n  - ".join(self.errors)
            return f"{base_msg}:\n  - {error_details}"
        return base_msg
        
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "type": "StateValidationError",
            "message": self.message,
            "errors": self.errors,
            "context": self.context,
            "timestamp": datetime.now().isoformat()
        }


def validate_state(state: dict, required_fields: Optional[List[str]] = None) -> tuple:
    """
    验证状态完整性
    
    生产环境增强:
    - 类型检查
    - 必需字段检查
    - 业务逻辑约束检查 (task_id, iteration, agent_state)
    - 递归验证 (可选，暂未实现)
    
    Args:
        state: 待验证的状态
        required_fields: 必需字段列表
    
    Returns:
        (is_valid, errors) 元组
        - is_valid: bool
        - errors: List[str] 错误信息列表
    """
    errors = []
    
    # 1. 基础类型检查
    if state is None:
        return False, ["State is None"]
    
    if not isinstance(state, dict):
        return False, [f"State must be a dict, got {type(state)}"]
    
    # 2. 检查必需字段
    if required_fields:
        for field in required_fields:
            if field not in state:
                errors.append(f"Missing required field: {field}")
    
    # 3. 验证 task_id (如果存在)
    if "task_id" in state:
        task_id = state["task_id"]
        if not isinstance(task_id, str):
            errors.append(f"task_id must be a string, got {type(task_id)}")
        elif not task_id:
            errors.append("task_id cannot be empty")
    
    # 4. 验证 iteration
    if "iteration" in state:
        iteration = state["iteration"]
        if not isinstance(iteration, int) or iteration < 0:
            errors.append(f"Invalid iteration: {iteration} (must be non-negative int)")
        else:
            # 检查是否超过最大迭代次数 (如果存在 max_iterations)
            max_iterations = state.get("max_iterations")
            if isinstance(max_iterations, int) and iteration > max_iterations:
                errors.append(f"iteration ({iteration}) exceeds max_iterations ({max_iterations})")
    
    # 5. 验证 agent_state
    if "agent_state" in state:
        agent_state = state["agent_state"]
        # 兼容 Enum 和字符串
        valid_states = {
            CoreAgentState.IDLE, CoreAgentState.THINKING, 
            CoreAgentState.ACTING, CoreAgentState.OBSERVING,
            CoreAgentState.FINISHED, CoreAgentState.ERROR
        }
        # 扩展支持字符串形式的 Enum 值
        valid_state_values = {s.value for s in valid_states}
        
        is_valid_enum = isinstance(agent_state, CoreAgentState) and agent_state in valid_states
        is_valid_str = isinstance(agent_state, str) and agent_state in valid_state_values
        
        if not (is_valid_enum or is_valid_str):
            errors.append(f"Invalid agent_state: {agent_state}")
            
    # 6. 验证 messages (如果存在，应为列表)
    if "messages" in state and not isinstance(state["messages"], list):
        errors.append(f"messages must be a list, got {type(state['messages'])}")

    return len(errors) == 0, errors


def validate_state_transition(
    from_state: Any,
    to_state: Any
) -> bool:
    """
    验证状态转换是否有效
    
    生产环境增强：
    - 支持字符串和 Enum 类型输入
    - 记录非法转换日志
    - 处理 None 值
    
    Args:
        from_state: 源状态 (Enum 或 str)
        to_state: 目标状态 (Enum 或 str)
    
    Returns:
        是否为有效转换
    """
    # 0. 定义有效的状态转换
    # 转换为字符串以便统一处理
    valid_transitions = {
        CoreAgentState.IDLE.value: {CoreAgentState.THINKING.value, CoreAgentState.ERROR.value},
        CoreAgentState.THINKING.value: {
            CoreAgentState.ACTING.value, 
            CoreAgentState.FINISHED.value, 
            CoreAgentState.ERROR.value
        },
        CoreAgentState.ACTING.value: {CoreAgentState.OBSERVING.value, CoreAgentState.ERROR.value},
        CoreAgentState.OBSERVING.value: {
            CoreAgentState.THINKING.value, 
            CoreAgentState.FINISHED.value, 
            CoreAgentState.ERROR.value
        },
        CoreAgentState.FINISHED.value: {CoreAgentState.IDLE.value},  # 可以重新开始
        CoreAgentState.ERROR.value: {CoreAgentState.IDLE.value, CoreAgentState.THINKING.value},  # 可以重试
    }
    
    # 1. 规范化输入
    def _normalize(s: Any) -> Optional[str]:
        if s is None:
            return None
        if hasattr(s, "value"):  # Enum
            return s.value
        return str(s)
        
    from_str = _normalize(from_state)
    to_str = _normalize(to_state)
    
    # 2. 检查空值
    if not from_str or not to_str:
        logger.warning("Invalid state transition with None: %s -> %s", from_state, to_state)
        return False
        
    # 3. 检查转换有效性
    allowed = valid_transitions.get(from_str)
    
    if allowed is None:
        logger.warning("Unknown source state: %s", from_str)
        return False
        
    if to_str in allowed:
        return True
    else:
        logger.warning(
            "Invalid state transition detected: %s -> %s. "
            "Allowed transitions from %s: %s",
            from_str, to_str, from_str, allowed
        )
        return False


# ========== 基础状态定义 ==========

class LangGraphState(TypedDict, total=False):
    """
    LangGraph 统一状态定义
    
    基于现有 AgentCore、Memory、Planner 等模块的数据结构，
    定义 LangGraph 图执行过程中的状态。
    
    使用 total=False 使所有字段可选，便于部分更新。
    
    生产环境增强:
    - 追踪信息（trace_id, span_id）
    - 时间戳（start_time, end_time）
    - 版本信息
    - 快照支持
    """
    # ========== 基础信息 ==========
    task_id: str
    input: str
    
    # ========== 追踪信息 ==========
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    
    # ========== 消息历史 ==========
    # 使用 Annotated 实现消息自动追加
    messages: Annotated[List[dict], add_messages]
    
    # ========== 复用 AgentCore 的状态 ==========
    agent_state: CoreAgentState  # idle/thinking/acting/observing/finished/error
    react_steps: Annotated[List[ReActStep], add_steps]
    current_thinking: Optional[ThinkingResult]
    
    # ========== 复用 Planner 的计划 ==========
    plan: Optional[Plan]
    current_step_index: int
    planning_strategy: PlanningStrategy
    
    # ========== 复用 Memory 的记忆 ==========
    working_memory: List[MemoryItem]
    retrieved_context: List[dict]
    
    # ========== 输出 ==========
    output: Optional[str]
    error: Optional[str]
    
    # ========== 控制 ==========
    iteration: int
    max_iterations: int
    
    # ========== 时间信息 ==========
    start_time: float
    end_time: Optional[float]
    last_update: float
    
    # ========== 元数据 ==========
    metadata: Dict[str, Any]
    
    # ========== 版本和快照 ==========
    state_version: str
    snapshot_id: Optional[str]
    
    # ========== 上下文 ==========
    context: Dict[str, Any]


class MultiAgentState(LangGraphState, total=False):
    """
    多智能体扩展状态
    
    用于 Supervisor 模式和智能体网络
    
    生产环境增强:
    - 智能体状态跟踪
    - 通信历史
    - 协调统计
    """
    # ========== 智能体协调 ==========
    current_agent: str
    available_agents: List[str]
    agent_status: Dict[str, str]  # 每个智能体的状态
    
    # ========== 任务分配 ==========
    agent_tasks: List[AgentTask]
    task_assignments: Dict[str, AgentTask]
    task_queue: List[AgentTask]  # 待分配的任务队列
    
    # ========== 协作通信 ==========
    agent_messages: Annotated[List[AgentMessage], add_agent_messages]
    collaboration_results: Dict[str, Any]
    message_history: List[dict]  # 完整的通信历史
    
    # ========== 监督者决策 ==========
    supervisor_decisions: List[dict]
    next_action: str  # 下一步动作: agent_name 或 "FINISH"
    
    # ========== 协调统计 ==========
    rounds_completed: int
    max_rounds: int
    delegation_count: int
    
    # ========== 人工干预 ==========
    human_approval_required: bool
    human_feedback: Optional[str]


class ReflectionState(LangGraphState, total=False):
    """
    反思模式状态
    
    用于自我批判和改进的智能体
    
    生产环境增强:
    - 结构化评估
    - 改进跟踪
    - 质量指标
    """
    # ========== 草稿和修订 ==========
    draft: str
    critique: str
    revision_count: int
    max_revisions: int
    
    # ========== 反思历史 ==========
    reflections: List[str]
    improvements: List[dict]
    
    # ========== 结构化评估 ==========
    evaluation_scores: Dict[str, float]  # 各维度评分
    overall_score: float
    is_approved: bool
    approval_threshold: float
    
    # ========== 质量指标 ==========
    quality_metrics: Dict[str, Any]
    improvement_rate: float  # 相比上次的改进率


class PlanExecuteState(LangGraphState, total=False):
    """
    计划-执行模式状态
    
    用于先规划再执行的智能体
    
    生产环境增强:
    - 计划版本控制
    - 执行进度跟踪
    - 失败恢复
    """
    # ========== 计划管理 ==========
    original_plan: Optional[Plan]
    current_plan: Optional[Plan]
    replan_count: int
    max_replans: int
    plan_version: int  # 计划版本
    
    # ========== 步骤执行 ==========
    executed_steps: List[dict]
    pending_steps: List[PlanStep]
    failed_steps: List[dict]
    skipped_steps: List[dict]  # 跳过的步骤
    
    # ========== 执行控制 ==========
    should_replan: bool
    replan_reason: Optional[str]
    
    # ========== 进度跟踪 ==========
    total_steps: int
    completed_steps: int
    progress_percentage: float
    
    # ========== 依赖管理 ==========
    step_dependencies: Dict[str, List[str]]
    blocked_steps: List[str]


class TreeOfThoughtState(LangGraphState, total=False):
    """
    思维树状态
    
    用于多路径探索的智能体
    
    生产环境增强:
    - 节点追踪
    - 剪枝统计
    - 搜索历史
    """
    # ========== 思维树结构 ==========
    root_id: str
    root_thought: Optional[dict]
    current_beam: List[dict]  # 当前层的候选思维
    nodes: Dict[str, dict]  # 所有探索过的节点 {node_id: node_data}
    
    # ========== 搜索参数 ==========
    branching_factor: int
    beam_width: int
    max_depth: int
    current_depth: int
    
    # ========== 评分 ==========
    best_score: float
    best_path: List[str]
    thought_scores: Dict[str, float]
    
    # ========== 搜索统计 ==========
    total_nodes_generated: int
    total_nodes_evaluated: int
    pruned_nodes: int
    
    # ========== 搜索历史 ==========
    search_history: List[dict]
    memory_id: Optional[str]  # 关联的记忆ID


class WorkflowState(LangGraphState, total=False):
    """
    工作流状态
    
    用于从 WorkflowDefinition 转换的图
    
    生产环境增强:
    - 条件评估结果
    - 循环控制
    - 错误处理
    """
    # ========== 工作流信息 ==========
    workflow_id: str
    workflow_name: str
    workflow_version: str
    
    # ========== 步骤状态 ==========
    current_step_id: str
    step_results: Dict[str, Any]
    step_status: Dict[str, str]  # 每个步骤的状态
    
    # ========== 变量和表达式 ==========
    variables: Dict[str, Any]
    computed_values: Dict[str, Any]  # 计算得到的值
    
    # ========== 审批状态 ==========
    approval_required: bool
    approval_status: Optional[str]
    approvers: List[str]
    approval_history: List[dict]
    
    # ========== 条件和循环 ==========
    condition_results: Dict[str, bool]
    loop_counters: Dict[str, int]
    max_loop_iterations: int
    
    # ========== 错误处理 ==========
    retry_counts: Dict[str, int]
    error_handlers: Dict[str, str]


# ========== 高级模式状态 ==========

class LATSState(LangGraphState, total=False):
    """
    语言智能体树搜索状态
    
    用于 MCTS + LLM 的智能体搜索
    
    基于论文: Language Agent Tree Search
    """
    # ========== LATS 核心状态 ==========
    root_id: str
    nodes: Dict[str, dict]           # 所有节点 {node_id: node_data}
    current_node_id: str             # 当前节点
    
    # ========== MCTS 参数 ==========
    exploration_weight: float        # 探索权重
    simulation_depth: int            # 模拟深度
    
    # ========== 搜索状态 ==========
    best_trajectory: List[str]       # 最佳轨迹
    best_reward: float
    
    # ========== 旧字段兼容 (保留以防万一) ==========
    root_node: Optional[dict]
    current_node: Optional[dict]
    node_children: Dict[str, List[str]]
    node_values: Dict[str, float]
    node_visits: Dict[str, int]
    exploration_constant: float
    max_simulations: int
    simulation_count: int
    max_depth: int
    selected_path: List[str]
    expanded_actions: List[dict]
    simulation_result: Optional[dict]
    reflections: Annotated[List[dict], add_thoughts]
    evaluations: List[dict]
    backprop_values: Dict[str, float]
    best_solution: Optional[str]
    solution_score: float
    solution_path: List[str]
    total_nodes: int
    total_simulations: int
    average_depth: float


class SelfDiscoverState(LangGraphState, total=False):
    """
    自我发现状态
    
    用于动态发现和组合推理结构的智能体
    
    基于论文: Self-Discover: Large Language Models Self-Compose Reasoning Structures
    """
    # ========== 推理模块 ==========
    available_modules: Dict[str, dict]  # 可用的推理模块 {id: info}
    selected_modules: List[str]  # 选择的模块ID
    adapted_modules: List[dict]  # 适配后的模块
    module_scores: Dict[str, float]  # 模块相关性评分
    
    # ========== 任务分析 ==========
    task_type: str
    task_keywords: List[str]
    task_complexity: float
    
    # ========== 推理结构 ==========
    reasoning_structure: Optional[dict]  # 组合的推理结构
    structure_template: str
    structure_version: int
    
    # ========== 执行状态 ==========
    current_module: Optional[str]
    module_results: Dict[str, Any]
    execution_order: List[str]
    
    # ========== 学习记录 ==========
    learned_structures: Dict[str, dict]  # task_type -> structure
    structure_effectiveness: Dict[str, float]
    
    # ========== 最终输出 ==========
    structured_output: Optional[dict]
    confidence: float


class ReflexionState(ReflectionState, total=False):
    """
    Reflexion 状态
    
    扩展基本反思，增加经验学习
    
    基于论文: Reflexion: Language Agents with Verbal Reinforcement Learning
    """
    # ========== 经验学习 ==========
    experiences: Annotated[List[dict], add_experiences]  # 过去的经验
    lessons_learned: List[str]  # 学到的教训
    success_patterns: List[dict]  # 成功模式
    failure_patterns: List[dict]  # 失败模式
    
    # ========== 试验跟踪 ==========
    trial_count: int
    max_trials: int
    trial_history: List[dict]
    
    # ========== 细粒度反馈 ==========
    missing_details: List[str]
    extra_details: List[str]
    factual_errors: List[str]
    
    # ========== 记忆集成 ==========
    memory_ids: List[str]
    relevant_experiences: List[dict]
    
    # ========== 改进跟踪 ==========
    improvement_suggestions: List[str]
    applied_improvements: List[dict]


class CompetitiveProgrammingState(LangGraphState, total=False):
    """
    竞争性编程状态
    
    用于解决编程问题的智能体
    
    参考: 美国计算机奥林匹克竞赛问题解决
    """
    # ========== 问题信息 ==========
    problem_statement: str
    problem_type: str  # dp, graph, math, etc.
    constraints: List[str]
    
    # ========== 情景记忆 ==========
    similar_problems: List[dict]  # 类似问题
    solution_templates: List[dict]  # 解决方案模板
    
    # ========== 代码生成 ==========
    generated_code: str
    code_language: str
    code_versions: List[dict]
    
    # ========== 测试状态 ==========
    test_cases: List[dict]
    test_results: List[dict]
    passed_tests: int
    failed_tests: int
    
    # ========== 调试信息 ==========
    error_messages: List[str]
    debug_traces: List[dict]
    fix_attempts: List[dict]
    
    # ========== 人工协作 ==========
    human_hints: List[str]
    human_approved: bool


class WebNavigationState(LangGraphState, total=False):
    """
    网页导航状态
    
    用于网页浏览和交互的智能体
    """
    # ========== 页面状态 ==========
    current_url: str
    page_title: str
    page_content: str
    page_elements: List[dict]  # 可交互元素
    
    # ========== 导航历史 ==========
    navigation_history: List[dict]
    visited_urls: List[str]
    
    # ========== 目标 ==========
    navigation_goal: str
    target_elements: List[str]
    
    # ========== 动作 ==========
    last_action: Optional[dict]
    action_history: List[dict]
    
    # ========== 提取的数据 ==========
    extracted_data: Dict[str, Any]
    screenshots: List[str]  # base64 encoded
    
    # ========== 会话 ==========
    session_id: str
    cookies: Dict[str, str]


class DataExtractionState(LangGraphState, total=False):
    """
    数据提取状态
    
    用于复杂数据提取任务的智能体
    """
    # ========== 源数据 ==========
    source_type: str  # document, web, api, etc.
    source_content: str
    source_metadata: Dict[str, Any]
    
    # ========== 提取模式 ==========
    extraction_schema: Dict[str, Any]  # 目标结构
    field_definitions: List[dict]
    
    # ========== 提取过程 ==========
    extracted_fields: Dict[str, Any]
    pending_fields: List[str]
    failed_fields: List[dict]
    
    # ========== 验证 ==========
    validation_rules: Dict[str, Any]
    validation_results: Dict[str, bool]
    
    # ========== 转换 ==========
    transformations: List[dict]
    normalized_data: Dict[str, Any]
    
    # ========== 输出 ==========
    final_output: Optional[dict]
    output_format: str  # json, csv, etc.


# ========== 状态工具函数 ==========

def copy_state(state: dict) -> dict:
    """
    深拷贝状态
    
    生产环境增强:
    - 优先尝试全量深拷贝
    - 失败时尝试逐字段深拷贝 (Field-wise Fallback)
    - 详细的错误记录
    
    Args:
        state: 原状态
    
    Returns:
        状态的深拷贝
    """
    if state is None:
        return {}
        
    try:
        # 1. 尝试全量深拷贝
        return copy.deepcopy(state)
    except Exception as e:
        # 记录全量失败原因
        logger.warning("Full state deepcopy failed: %s. Switching to robust field-wise copy.", e)
        
        # 2. 逐字段深拷贝
        new_state = {}
        for k, v in state.items():
            try:
                new_state[k] = copy.deepcopy(v)
            except Exception as field_e:
                logger.warning("Failed to deepcopy field '%s' (type: %s): %s. Keeping reference.", 
                               k, type(v).__name__, field_e)
                new_state[k] = v
                
        return new_state


def merge_states(base: dict, update: dict) -> dict:
    """
    合并两个状态
    
    生产环境增强:
    - 集成特定字段的 Reducer (add_messages 等)
    - 增强的类型安全和异常处理
    - 使用 merge_dicts 进行字典合并
    
    Args:
        base: 基础状态
        update: 更新状态
    
    Returns:
        合并后的状态
    """
    if base is None:
        base = {}
    if update is None:
        return copy_state(base)
        
    try:
        # 1. 创建副本
        result = copy_state(base)
        
        # 2. 定义已知字段的 Reducer 映射
        # 使用模块内定义的专用合并函数
        key_reducers = {
            "messages": add_messages,
            "react_steps": add_steps,
            "agent_messages": add_agent_messages,
            "experiences": add_experiences,
            "reflections": add_thoughts, # LATSState
        }
        
        for key, value in update.items():
            if value is None:
                continue
                
            # 3. 尝试使用特定 Reducer
            if key in key_reducers:
                try:
                    left_val = result.get(key)
                    # Reducer 函数通常能处理 None 输入，但传入 list 更安全
                    if left_val is None:
                        left_val = []
                    result[key] = key_reducers[key](left_val, value)
                    continue
                except Exception as e:
                    logger.warning("Failed to merge key '%s' using reducer: %s. Falling back to default.", key, e)
            
            # 4. 默认合并逻辑
            current_val = result.get(key)
            
            if current_val is not None:
                if isinstance(current_val, list) and isinstance(value, list):
                    # 列表追加
                    result[key] = current_val + value
                elif isinstance(current_val, dict) and isinstance(value, dict):
                    # 字典合并
                    result[key] = merge_dicts(current_val, value)
                else:
                    # 直接替换
                    result[key] = value
            else:
                # 基础状态中不存在或为 None，直接赋值
                result[key] = value
        
        return result
        
    except Exception as e:
        logger.error("Critical error in merge_states: %s", e)
        # 发生严重错误时，返回 base 以保证稳定性，但记录错误
        return base


def reset_state(state: dict, keep_fields: Optional[List[str]] = None) -> dict:
    """
    重置状态（保留指定字段）
    
    生产环境增强:
    - 默认保留字段配置
    - 完整重置逻辑 (清空列表，重置计数器)
    - 状态验证和时间戳更新
    
    Args:
        state: 原状态
        keep_fields: 要保留的字段列表
    
    Returns:
        重置后的状态
    """
    if state is None:
        return {}
        
    # 默认保留的元数据字段
    default_keep = [
        "task_id", 
        "input", 
        "trace_id", 
        "span_id", # 保留 trace span id
        "metadata", 
        "context", 
        "start_time", 
        "max_iterations", # 保留配置
        "planning_strategy" # 保留策略
    ]
    
    # 合并默认和用户指定的保留字段
    fields_to_keep = set(default_keep)
    if keep_fields:
        fields_to_keep.update(keep_fields)
    
    result = {}
    
    try:
        # 1. 保留指定字段 (使用深拷贝以防意外修改)
        for field in fields_to_keep:
            if field in state:
                result[field] = copy_state({field: state[field]})[field]
        
        # 2. 重置控制字段为初始值
        result["iteration"] = 0
        result["agent_state"] = CoreAgentState.IDLE
        result["output"] = None
        result["error"] = None
        result["current_thinking"] = None
        result["plan"] = None
        result["current_step_index"] = 0
        
        # 3. 清空列表字段 (显式设置为空列表)
        result["messages"] = []
        result["react_steps"] = []
        result["working_memory"] = []
        result["retrieved_context"] = []
        
        # 4. 更新时间戳
        result["last_update"] = time.time()
        result["end_time"] = None
        
        # 5. 重置版本信息 (如果是从旧版本/不同类型重置)
        result["state_version"] = STATE_VERSION
        result["snapshot_id"] = None
        
        return result
    except Exception as e:
        logger.error("Error resetting state: %s. Returning safe empty state with ID.", e)
        # 发生错误时，尽量返回一个包含基本 ID 的安全状态
        fallback = {
            "task_id": state.get("task_id", "unknown_task"),
            "agent_state": CoreAgentState.ERROR,
            "error": f"State reset failed: {str(e)}"
        }
        return fallback


def create_state_snapshot(
    state: dict, 
    snapshot_id: Optional[str] = None,
    description: Optional[str] = None
) -> dict:
    """
    创建状态快照
    
    生产环境增强:
    - 自动生成 ID
    - 包含详细的版本和元数据信息
    - 健壮的错误处理
    - 支持描述信息
    
    Args:
        state: 当前状态
        snapshot_id: 可选的快照ID
        description: 可选的快照描述
    
    Returns:
        快照字典
    """
    if state is None:
        logger.warning("Attempted to create snapshot of None state")
        return {
            "snapshot_id": "error_snapshot",
            "timestamp": datetime.now().isoformat(),
            "error": "State is None"
        }

    try:
        snap_id = snapshot_id or f"snap_{uuid.uuid4().hex[:12]}"
        timestamp = datetime.now().isoformat()
        
        # 提取关键元数据
        metadata = {
            "task_id": state.get("task_id"),
            "trace_id": state.get("trace_id"),
            "span_id": state.get("span_id"),
            "agent_state": str(state.get("agent_state", "unknown")),
            "iteration": state.get("iteration", 0),
            "current_step_index": state.get("current_step_index", 0),
            "description": description or "Automatic snapshot"
        }
        
        return {
            "snapshot_id": snap_id,
            "timestamp": timestamp,
            "state": copy_state(state),
            "state_version": STATE_VERSION,
            "metadata": metadata,
            # "hash": None # 未来可以添加状态哈希用于完整性校验
        }
    except Exception as e:
        logger.error("Error creating state snapshot: %s", e)
        return {
            "snapshot_id": "error_snapshot",
            "timestamp": datetime.now().isoformat(),
            "error": str(e),
            "partial_metadata": {
                "task_id": state.get("task_id") if isinstance(state, dict) else None
            }
        }


def restore_from_snapshot(snapshot: dict) -> dict:
    """
    从快照恢复状态
    
    生产环境增强:
    - 验证快照完整性 (类型, 必需字段)
    - 版本兼容性检查
    - 深度复制以防止修改快照源
    - 更新恢复元数据 (时间, 来源快照ID)
    
    Args:
        snapshot: 快照字典
    
    Returns:
        恢复的状态字典
        
    Raises:
        ValueError: 如果快照无效
    """
    if snapshot is None:
        raise ValueError("Cannot restore from None snapshot")
        
    if not isinstance(snapshot, dict):
        raise ValueError(f"Invalid snapshot type: {type(snapshot)}")
        
    if "state" not in snapshot:
        raise ValueError("Invalid snapshot: missing 'state' field")
    
    try:
        # 1. 检查版本兼容性
        snapshot_version = snapshot.get("state_version", "unknown")
        if snapshot_version != STATE_VERSION:
            logger.warning(
                "State version mismatch during restoration. Snapshot: %s, Current: %s. "
                "Incompatibilities may occur.",
                snapshot_version, STATE_VERSION
            )
            
        # 2. 深度复制状态 (使用 copy_state 确保安全)
        # 注意：copy_state 会处理深拷贝逻辑
        restored_state = copy_state(snapshot["state"])
        
        # 3. 更新关键控制字段
        # 恢复时通常更新最后更新时间
        now = time.time()
        restored_state["last_update"] = now
        
        # 4. 更新元数据
        if "metadata" not in restored_state:
            restored_state["metadata"] = {}
            
        # 记录恢复来源信息
        restored_state["metadata"].update({
            "restored_from_snapshot_id": snapshot.get("snapshot_id", "unknown"),
            "restored_at": datetime.now().isoformat(),
            "restored_from_version": snapshot_version
        })
        
        # 显式设置当前使用的 snapshot_id
        restored_state["snapshot_id"] = snapshot.get("snapshot_id")
        
        logger.info("Successfully restored state from snapshot %s", snapshot.get("snapshot_id"))
        return restored_state
        
    except Exception as e:
        logger.error("Error restoring from snapshot: %s", e)
        # 恢复失败通常是严重错误，应该抛出以便调用者处理
        raise ValueError(f"Failed to restore state from snapshot: {e}") from e


def serialize_state(state: dict) -> str:
    """
    序列化状态为 JSON 字符串
    
    生产环境增强:
    - 使用自定义 Encoder 支持复杂类型 (UUID, Enum, Pydantic, datetime, set)
    - 递归处理嵌套结构
    - 健壮的错误处理与回退机制
    
    Args:
        state: 状态字典
    
    Returns:
        JSON 字符串
    """
    if state is None:
        return "{}"
    
    class StateEncoder(json.JSONEncoder):
        def default(self, o: Any) -> Any:
            obj = o
            try:
                # 1. Pydantic 模型
                if hasattr(obj, 'model_dump'):
                    return obj.model_dump()

                # 2. 带有 to_dict 方法的对象
                if hasattr(obj, 'to_dict'):
                    return obj.to_dict()

                # 3. 日期时间
                if isinstance(obj, datetime):
                    return obj.isoformat()

                # 4. UUID
                if isinstance(obj, uuid.UUID):
                    return str(obj)

                # 5. 枚举
                if isinstance(obj, Enum):
                    return obj.value

                # 6. 集合 (转为列表)
                if isinstance(obj, set):
                    return list(obj)

                # 7. 一般对象 (尝试 __dict__)
                if hasattr(obj, '__dict__'):
                    return obj.__dict__

                # 8. 默认处理 (会抛出 TypeError)
                return super().default(obj)

            except TypeError:
                # 最后的安全网：转换为字符串
                logger.debug("Type %s not serializable, converting to string.", type(obj).__name__)
                return str(obj)
            except Exception as e:
                logger.warning("Error serializing object of type %s: %s", type(obj).__name__, e)
                return str(obj)

    try:
        # 使用 ensure_ascii=False 支持中文，cls 指定自定义 Encoder
        return json.dumps(state, cls=StateEncoder, ensure_ascii=False)
    except Exception as e:
        logger.error("Critical error serializing state: %s", e)
        # 严重失败时的回退
        return json.dumps({
            "error": "State serialization failed",
            "reason": str(e),
            "timestamp": datetime.now().isoformat()
        })


def deserialize_state(json_str: str) -> dict:
    """
    从 JSON 字符串反序列化状态
    
    生产环境增强:
    - 健壮的 JSON 解析
    - 自动恢复枚举类型 (CoreAgentState, PlanningStrategy)
    - 基础类型检查与容错
    - 错误处理
    
    Args:
        json_str: JSON 字符串
    
    Returns:
        状态字典
    """
    # 1. 基础检查
    if not json_str:
        return {}
    
    # 容错：如果已经是字典，直接返回
    if isinstance(json_str, dict):
        return json_str
        
    if not isinstance(json_str, str):
        logger.warning("deserialize_state expected string, got %s", type(json_str))
        return {}

    # 2. JSON 解析
    try:
        state = json.loads(json_str)
    except json.JSONDecodeError as e:
        logger.error("Error decoding JSON state: %s", e)
        return {}
    
    if not isinstance(state, dict):
        logger.warning("Deserialized state is not a dict: %s", type(state))
        return {}
    
    # 3. 恢复 CoreAgentState
    if "agent_state" in state:
        val = state["agent_state"]
        if not isinstance(val, CoreAgentState):
            try:
                state["agent_state"] = CoreAgentState(val)
            except ValueError:
                # 尝试查找匹配的值 (兼容字符串或数值)
                found = False
                for member in CoreAgentState:
                    if str(member.value) == str(val) or member.name == str(val):
                        state["agent_state"] = member
                        found = True
                        break
                
                if not found:
                    logger.warning("Unknown agent_state: %s, resetting to IDLE", val)
                    state["agent_state"] = CoreAgentState.IDLE
    
    # 4. 恢复 PlanningStrategy
    if "planning_strategy" in state:
        val = state["planning_strategy"]
        if not isinstance(val, PlanningStrategy):
            try:
                state["planning_strategy"] = PlanningStrategy(val)
            except ValueError:
                # 尝试查找匹配的值
                found = False
                for member in PlanningStrategy:
                    if str(member.value) == str(val) or member.name == str(val):
                        state["planning_strategy"] = member
                        found = True
                        break
                        
                if not found:
                    logger.warning("Invalid planning_strategy: %s, defaulting to REACT", val)
                    state["planning_strategy"] = PlanningStrategy.REACT
            
    return state


def get_state_summary(state: dict) -> dict:
    """
    获取状态摘要
    
    生产环境增强:
    - 更丰富的信息 (步骤数, 消息数, 耗时)
    - 安全访问 (处理字段类型不匹配)
    - 智能格式化 (状态字符串, 时间格式)
    
    Args:
        state: 状态字典
    
    Returns:
        摘要字典
    """
    if not state:
        return {}
        
    # 安全获取长度
    def safe_len(val: Any) -> int:
        if isinstance(val, (list, tuple, dict, set)):
            return len(val)
        return 0

    # 格式化智能体状态
    def format_agent_state(s: Any) -> str:
        if hasattr(s, "value"): # Enum
            return str(s.value)
        if hasattr(s, "name"):
            return s.name
        return str(s)

    # 计算持续时间
    start_time = state.get("start_time")
    duration = 0.0
    if isinstance(start_time, (int, float)):
        duration = time.time() - start_time
    
    # 处理最后更新时间
    last_update = state.get("last_update")
    last_update_str = ""
    if isinstance(last_update, (int, float)):
        try:
            last_update_str = datetime.fromtimestamp(last_update).isoformat()
        except (ValueError, OSError):
            last_update_str = str(last_update)
    else:
        last_update_str = str(last_update) if last_update else datetime.now().isoformat()

    return {
        "task_id": state.get("task_id"),
        "agent_state": format_agent_state(state.get("agent_state", "unknown")),
        "iteration": state.get("iteration", 0),
        "max_iterations": state.get("max_iterations", 10),
        
        # 状态标志
        "has_output": state.get("output") is not None,
        "has_error": state.get("error") is not None,
        "has_plan": state.get("plan") is not None,
        "has_thinking": state.get("current_thinking") is not None,
        
        # 计数统计
        "message_count": safe_len(state.get("messages")),
        "step_count": safe_len(state.get("react_steps")),
        "memory_count": safe_len(state.get("working_memory")),
        
        # 上下文信息
        "trace_id": state.get("trace_id"),
        "span_id": state.get("span_id"),
        "last_update": last_update_str,
        "duration_seconds": round(duration, 2),
        "state_version": state.get("state_version", "unknown")
    }


def compare_states(
    state1: dict, 
    state2: dict, 
    ignore_keys: Optional[List[str]] = None
) -> dict:
    """
    比较两个状态的差异
    
    生产环境增强:
    - 深度递归比较 (对于 dict)
    - 可配置的忽略字段
    - 详细的变更报告
    - 健壮的类型处理
    
    Args:
        state1: 第一个状态
        state2: 第二个状态
        ignore_keys: 要忽略的键列表
    
    Returns:
        差异字典 {'added': {}, 'removed': {}, 'changed': {}}
    """
    if state1 is None: state1 = {}
    if state2 is None: state2 = {}
    
    # 默认忽略的时间戳和易变字段
    default_ignore = {"last_update", "timestamp", "start_time", "end_time", "duration"}
    keys_to_ignore = set(default_ignore)
    if ignore_keys:
        keys_to_ignore.update(ignore_keys)
    
    diff = {
        "added": {},    # key -> new_value
        "removed": {},  # key -> old_value
        "changed": {}   # key -> {"old": ..., "new": ...} or sub-diff
    }
    
    all_keys = set(state1.keys()) | set(state2.keys())
    
    for key in all_keys:
        if key in keys_to_ignore:
            continue
            
        val1 = state1.get(key)
        val2 = state2.get(key)
        
        # 1. 检查存在性
        if key not in state1:
            diff["added"][key] = val2
            continue
        if key not in state2:
            diff["removed"][key] = val1
            continue
            
        # 2. 检查值相等性
        # 优先使用直接相等比较
        if val1 == val2:
            continue
            
        # 3. 处理特定类型的深度比较 (仅对 dict)
        if isinstance(val1, dict) and isinstance(val2, dict):
            # 递归比较
            # 子级比较不继承 ignore_keys，但会应用 default_ignore
            sub_diff = compare_states(val1, val2, ignore_keys=None) 
            # 只有当子级有差异时才记录
            if sub_diff["added"] or sub_diff["removed"] or sub_diff["changed"]:
                diff["changed"][key] = sub_diff
            continue
            
        # 4. 处理列表比较 (简单长度和内容概览)
        if isinstance(val1, list) and isinstance(val2, list):
            if len(val1) != len(val2):
                diff["changed"][key] = {
                    "old_len": len(val1),
                    "new_len": len(val2),
                    "msg": "List length changed"
                }
            else:
                # 长度相同但内容不同 (== check failed above)
                diff["changed"][key] = {
                    "old_type": "list",
                    "new_type": "list",
                    "len": len(val1),
                    "msg": "List content changed"
                }
            continue

        # 5. 尝试字符串化比较 (处理对象引用不同但内容相同的情况，如 Pydantic model 或 Enum)
        try:
            # 针对 Enum 的特殊处理
            if hasattr(val1, "value") and hasattr(val2, "value"):
                if val1.value == val2.value:
                    continue
            
            str1 = str(val1)
            str2 = str(val2)
            if str1 == str2:
                continue
            
            # 确实不同
            # 截断过长的字符串用于显示
            def truncate(s, limit=200):
                return s[:limit] + "..." if len(s) > limit else s

            diff["changed"][key] = {
                "old": truncate(str1),
                "new": truncate(str2)
            }
        except Exception:
            # 字符串转换失败，仍然视为不同
            diff["changed"][key] = {
                "old_type": type(val1).__name__,
                "new_type": type(val2).__name__,
                "msg": "Values differ and could not be compared by string"
            }
            
    return diff


def extract_execution_history(state: dict) -> List[dict]:
    """
    从状态中提取执行历史
    
    生产环境增强:
    - 聚合多种历史来源 (messages, steps, thoughts, experiences, agent_messages)
    - 统一数据格式
    - 基于时间戳排序
    - 健壮的类型转换
    
    Args:
        state: 状态字典
    
    Returns:
        按时间排序的执行历史列表
    """
    if not state:
        return []
        
    history = []
    
    # 辅助：获取时间戳 (返回 float)
    def get_timestamp(item: Any, default: float = 0.0) -> float:
        try:
            ts = None
            # 1. 尝试字典访问
            if isinstance(item, dict):
                ts = item.get("timestamp") or item.get("created_at") or item.get("time")
            # 2. 尝试属性访问
            elif hasattr(item, "timestamp"):
                ts = item.timestamp
            elif hasattr(item, "created_at"):
                ts = item.created_at
                
            if ts is None:
                return default
                
            # 3. 类型转换
            if isinstance(ts, (int, float)):
                return float(ts)
            if isinstance(ts, str):
                # 尝试解析 ISO 格式
                try:
                    # 替换 Z 为 +00:00 以兼容 fromisoformat (Python < 3.11 可能需要)
                    if ts.endswith('Z'):
                        ts = ts[:-1] + '+00:00'
                    return datetime.fromisoformat(ts).timestamp()
                except ValueError:
                    return default
            if isinstance(ts, datetime):
                return ts.timestamp()
        except Exception:
            return default
            
        return default

    # 1. 提取消息 (Messages)
    for i, msg in enumerate(state.get("messages", [])):
        # 规范化 msg
        msg_dict = msg
        if hasattr(msg, "model_dump"):
            msg_dict = msg.model_dump()
        elif hasattr(msg, "to_dict"):
            msg_dict = msg.to_dict()
        elif not isinstance(msg, dict):
            msg_dict = {"content": str(msg), "role": "unknown"}

        ts = get_timestamp(msg_dict)
        entry = {
            "type": "message",
            "index": i,
            "source": msg_dict.get("role", "unknown"),
            "content": msg_dict.get("content", ""),
            "metadata": msg_dict,
            "timestamp": ts
        }
        if ts > 0:
            entry["timestamp_str"] = datetime.fromtimestamp(ts).isoformat()
        history.append(entry)

    # 2. 提取 ReAct 步骤 (Steps)
    for i, step in enumerate(state.get("react_steps", [])):
        step_dict = {}
        if hasattr(step, 'model_dump'):
            step_dict = step.model_dump()
        elif hasattr(step, 'to_dict'):
            step_dict = step.to_dict()
        elif isinstance(step, dict):
            step_dict = step
        else:
            step_dict = {"content": str(step)}

        ts = get_timestamp(step_dict)
        entry = {
            "type": "step",
            "index": i,
            "source": "agent",
            "content": step_dict.get("action", ""),
            "details": step_dict,
            "timestamp": ts
        }
        if ts > 0:
            entry["timestamp_str"] = datetime.fromtimestamp(ts).isoformat()
        history.append(entry)
        
    # 3. 提取思维/反思 (Thoughts / Reflections)
    # 检查可能的字段名
    thoughts = state.get("reflections") or state.get("thoughts") or []
        
    for i, thought in enumerate(thoughts):
        thought_dict = {}
        if isinstance(thought, dict):
            thought_dict = thought
        elif hasattr(thought, "to_dict"):
            thought_dict = thought.to_dict()
        else:
            thought_dict = {"content": str(thought)}
            
        ts = get_timestamp(thought_dict)
        entry = {
            "type": "thought",
            "index": i,
            "source": "agent",
            "content": thought_dict.get("content", ""),
            "details": thought_dict,
            "timestamp": ts
        }
        if ts > 0:
            entry["timestamp_str"] = datetime.fromtimestamp(ts).isoformat()
        history.append(entry)

    # 4. 提取多智能体消息 (Agent Messages)
    for i, amsg in enumerate(state.get("agent_messages", [])):
        amsg_dict = {}
        if hasattr(amsg, "to_dict"):
            amsg_dict = amsg.to_dict()
        elif isinstance(amsg, dict):
            amsg_dict = amsg
        else:
            amsg_dict = {"content": str(amsg)}
            
        ts = get_timestamp(amsg_dict)
        entry = {
            "type": "agent_message",
            "index": i,
            "source": amsg_dict.get("sender", "unknown"),
            "content": amsg_dict.get("content", ""),
            "details": amsg_dict,
            "timestamp": ts
        }
        if ts > 0:
            entry["timestamp_str"] = datetime.fromtimestamp(ts).isoformat()
        history.append(entry)

    # 5. 提取已执行的计划步骤
    for i, p_step in enumerate(state.get("executed_steps", [])):
        p_step_dict = p_step if isinstance(p_step, dict) else {"content": str(p_step)}
        ts = get_timestamp(p_step_dict)
        entry = {
            "type": "plan_step",
            "index": i,
            "source": "planner",
            "content": p_step_dict.get("description", p_step_dict.get("content", "")),
            "details": p_step_dict,
            "timestamp": ts
        }
        if ts > 0:
            entry["timestamp_str"] = datetime.fromtimestamp(ts).isoformat()
        history.append(entry)

    # 排序：优先按时间戳排序
    history.sort(key=lambda x: x.get("timestamp", 0.0))
    
    return history


# ========== 状态类型注册 ==========

STATE_TYPES: Dict[str, type] = {
    "base": LangGraphState,
    "multi_agent": MultiAgentState,
    "reflection": ReflectionState,
    "plan_execute": PlanExecuteState,
    "tree_of_thought": TreeOfThoughtState,
    "workflow": WorkflowState,
    "lats": LATSState,
    "self_discover": SelfDiscoverState,
    "reflexion": ReflexionState,
    "competitive_programming": CompetitiveProgrammingState,
    "web_navigation": WebNavigationState,
    "data_extraction": DataExtractionState,
}


def get_state_type(type_name: str) -> Optional[type]:
    """
    获取状态类型
    
    生产环境增强:
    - 输入规范化 (小写, 去空格)
    - 容错处理 (支持连字符变体)
    - 类型检查
    - 调试日志
    
    Args:
        type_name: 类型名称
    
    Returns:
        状态类型或 None
    """
    if not type_name:
        return None
        
    if not isinstance(type_name, str):
        logger.warning("get_state_type expected str, got %s", type(type_name))
        return None
        
    # 1. 规范化输入
    normalized_name = type_name.strip().lower()
    
    # 2. 尝试直接获取
    state_type = STATE_TYPES.get(normalized_name)
    if state_type:
        return state_type
        
    # 3. 尝试常见变体 (如将连字符替换为下划线: multi-agent -> multi_agent)
    alt_name = normalized_name.replace("-", "_")
    state_type = STATE_TYPES.get(alt_name)
    
    if state_type is None:
        logger.debug(
            "State type '%s' not found in registry. Available: %s", 
            type_name, list(STATE_TYPES.keys())
        )
        
    return state_type


def list_state_types(verbose: bool = False) -> Union[List[str], Dict[str, str]]:
    """
    列出所有可用的状态类型
    
    生产环境增强:
    - 排序输出确保确定性
    - 支持详细模式 (返回描述)
    
    Args:
        verbose: 是否返回详细描述
    
    Returns:
        类型名称列表 (verbose=False) 或 {name: description} 字典 (verbose=True)
    """
    keys = sorted(list(STATE_TYPES.keys()))
    
    if not verbose:
        return keys
        
    details = {}
    for key in keys:
        cls = STATE_TYPES.get(key)
        if cls:
            # 提取文档字符串的第一行作为描述
            doc = (cls.__doc__ or "").strip().split('\n')[0]
            details[key] = doc or "No description available"
        else:
            details[key] = "Unknown type"
            
    return details


# 导入 Enum 用于序列化
from enum import Enum


# ========== 状态工厂函数 ==========

def create_initial_state(
    task_id: Optional[str] = None,
    input_text: str = "",
    max_iterations: int = 10,
    trace_id: Optional[str] = None,
    **kwargs
) -> LangGraphState:
    """
    创建初始状态
    
    生产环境增强:
    - 参数验证与自动纠正
    - 健壮的 ID 生成
    - 元数据初始化
    - 结构化日志记录
    
    Args:
        task_id: 任务ID（可选，自动生成）
        input_text: 输入文本
        max_iterations: 最大迭代次数 (default: 10, min: 1)
        trace_id: 追踪ID（可选，自动生成）
        **kwargs: 额外的状态字段
    
    Returns:
        初始化的 LangGraphState
    """
    # 1. 参数验证
    if max_iterations < 1:
        logger.warning("Invalid max_iterations: %s, using default 10", max_iterations)
        max_iterations = 10
        
    if input_text is None:
        input_text = ""
        
    # 2. ID 生成
    if not task_id:
        task_id = f"task_{uuid.uuid4().hex[:12]}"
        
    if not trace_id:
        trace_id = f"trace_{uuid.uuid4().hex[:16]}"
        
    span_id = f"span_{uuid.uuid4().hex[:8]}"
    
    # 3. 时间戳初始化
    now = time.time()
    
    # 4. 元数据处理
    metadata = kwargs.get("metadata")
    if metadata is None:
        metadata = {}
    elif not isinstance(metadata, dict):
        logger.warning("metadata must be a dict, got %s. Resetting to empty.", type(metadata))
        metadata = {}
        
    # 注入基础元数据
    metadata.setdefault("created_at", datetime.fromtimestamp(now).isoformat())
    metadata.setdefault("creator", "create_initial_state")
    
    # 5. 上下文处理
    context = kwargs.get("context")
    if context is None:
        context = {}
    elif not isinstance(context, dict):
        logger.warning("context must be a dict, got %s. Resetting to empty.", type(context))
        context = {}
        
    # 6. 过滤 kwargs 以避免重复键错误 (已经提取了 metadata 和 context)
    extra_fields = {k: v for k, v in kwargs.items() if k not in ["metadata", "context"]}
    
    # 7. 构建状态
    state = LangGraphState(
        task_id=task_id,
        input=input_text,
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=kwargs.get("parent_span_id"), # 允许从 kwargs 传入
        
        # 消息与历史
        messages=[],
        
        # 代理核心状态
        agent_state=CoreAgentState.IDLE,
        react_steps=[],
        current_thinking=None,
        
        # 规划
        plan=None,
        current_step_index=0,
        planning_strategy=PlanningStrategy.REACT,
        
        # 记忆
        working_memory=[],
        retrieved_context=[],
        
        # 结果
        output=None,
        error=None,
        
        # 控制
        iteration=0,
        max_iterations=max_iterations,
        
        # 时间
        start_time=now,
        end_time=None,
        last_update=now,
        
        # 元数据与版本
        metadata=metadata,
        state_version=STATE_VERSION,
        snapshot_id=None,
        
        # 上下文
        context=context,
        
        # 额外字段
        **extra_fields
    )
    
    logger.debug("Created initial state for task %s (trace: %s)", task_id, trace_id)
    return state


def create_multi_agent_state(
    task_id: Optional[str] = None,
    input_text: str = "",
    agents: Optional[List[str]] = None,
    max_rounds: int = 10,
    **kwargs
) -> MultiAgentState:
    """
    创建多智能体初始状态
    
    生产环境增强：
    - 参数验证 (max_rounds, agents)
    - 智能体列表去重与规范化
    - 状态初始化 (IDLE)
    - 健壮的 ID 生成
    
    Args:
        task_id: 任务ID
        input_text: 输入文本
        agents: 可用智能体列表
        max_rounds: 最大轮次 (default: 10, min: 1)
        **kwargs: 额外的状态字段
    
    Returns:
        初始化的 MultiAgentState
    """
    # 1. 参数验证
    if max_rounds < 1:
        logger.warning("Invalid max_rounds: %s, using default 10", max_rounds)
        max_rounds = 10
        
    base = create_initial_state(task_id, input_text, **kwargs)
    
    # 2. 智能体列表处理
    agents = agents or []
    if not isinstance(agents, list):
        logger.warning("agents must be a list, got %s. Using empty list.", type(agents))
        agents = []
    
    # 验证智能体名称 (去重, 去空, 规范化)
    unique_agents = []
    seen = set()
    for agent in agents:
        if agent and isinstance(agent, str):
            clean_agent = agent.strip()
            if clean_agent and clean_agent not in seen:
                unique_agents.append(clean_agent)
                seen.add(clean_agent)
        elif agent:
            logger.warning("Invalid agent name type: %s, skipping", type(agent))
    
    # 3. 初始化智能体状态
    # 默认为 IDLE
    initial_agent_status = {agent: "idle" for agent in unique_agents}
    
    # 4. 构建多智能体状态
    # 显式转换 base 为 dict 并解包，虽然 MultiAgentState 继承自 LangGraphState，
    # 但类型提示可能不完全兼容直接解包 LangGraphState 对象到 kwargs
    # 不过 TypedDict 在运行时表现为 dict，所以 **base 是安全的
    
    return MultiAgentState(
        **base,
        current_agent="",
        available_agents=unique_agents,
        agent_status=initial_agent_status,
        agent_tasks=[],
        task_assignments={},
        task_queue=[],
        agent_messages=[],
        collaboration_results={},
        message_history=[],
        supervisor_decisions=[],
        next_action="",
        rounds_completed=0,
        max_rounds=max_rounds,
        delegation_count=0,
        human_approval_required=False,
        human_feedback=None,
    )


def create_reflection_state(
    task_id: Optional[str] = None,
    input_text: str = "",
    max_revisions: int = 3,
    approval_threshold: float = 0.8,
    **kwargs
) -> ReflectionState:
    """
    创建反思模式初始状态
    
    生产环境增强：
    - 参数验证 (max_revisions, approval_threshold)
    - 阈值自动归一化
    - 默认值优化
    
    Args:
        task_id: 任务ID
        input_text: 输入文本
        max_revisions: 最大修订次数 (default: 3, min: 1)
        approval_threshold: 批准阈值 (0.0 - 1.0, default: 0.8)
        **kwargs: 额外的状态字段
    
    Returns:
        初始化的 ReflectionState
    """
    # 1. 参数验证与纠正
    if max_revisions < 1:
        logger.warning("Invalid max_revisions: %s, using default 3", max_revisions)
        max_revisions = 3
        
    # 阈值验证与归一化
    if approval_threshold < 0.0:
        logger.warning("approval_threshold %s < 0.0, clamping to 0.0", approval_threshold)
        approval_threshold = 0.0
    elif approval_threshold > 1.0:
        logger.warning("approval_threshold %s > 1.0, clamping to 1.0", approval_threshold)
        approval_threshold = 1.0

    # 2. 创建基础状态
    base = create_initial_state(task_id, input_text, **kwargs)
    
    # 3. 构建反思状态
    return ReflectionState(
        **base,
        draft="",
        critique="",
        revision_count=0,
        max_revisions=max_revisions,
        reflections=[],
        improvements=[],
        evaluation_scores={},
        overall_score=0.0,
        is_approved=False,
        approval_threshold=approval_threshold,
        quality_metrics={},
        improvement_rate=0.0,
    )


def create_plan_execute_state(
    task_id: Optional[str] = None,
    input_text: str = "",
    max_replans: int = 3,
    strategy: PlanningStrategy = PlanningStrategy.PLAN_EXECUTE,
    **kwargs
) -> PlanExecuteState:
    """
    创建计划-执行模式初始状态
    
    生产环境增强：
    - 参数验证 (max_replans)
    - 策略验证与自动纠正
    - 默认值优化
    
    Args:
        task_id: 任务ID
        input_text: 输入文本
        max_replans: 最大重新规划次数 (default: 3, min: 0)
        strategy: 规划策略 (default: PLAN_EXECUTE)
        **kwargs: 额外的状态字段
    
    Returns:
        初始化的 PlanExecuteState
    """
    # 1. 参数验证
    if max_replans < 0:
        logger.warning("Invalid max_replans: %s, using default 3", max_replans)
        max_replans = 3
        
    # 2. 验证与转换策略
    if not isinstance(strategy, PlanningStrategy):
        try:
            if isinstance(strategy, str):
                # 尝试通过值或名称查找
                found = False
                strategy_str = strategy.upper()
                for member in PlanningStrategy:
                    if member.value == strategy or member.name == strategy_str:
                        strategy = member
                        found = True
                        break
                
                if not found:
                    logger.warning("Unknown strategy string: %s, using PLAN_EXECUTE", strategy)
                    strategy = PlanningStrategy.PLAN_EXECUTE
            else:
                logger.warning("Invalid strategy type: %s, using PLAN_EXECUTE", type(strategy))
                strategy = PlanningStrategy.PLAN_EXECUTE
        except (ValueError, AttributeError):
            logger.warning("Error parsing strategy: %s, using PLAN_EXECUTE", strategy)
            strategy = PlanningStrategy.PLAN_EXECUTE

    # 3. 创建基础状态
    base = create_initial_state(task_id, input_text, **kwargs)
    base["planning_strategy"] = strategy
    
    # 4. 构建计划-执行状态
    return PlanExecuteState(
        **base,
        original_plan=None,
        current_plan=None,
        replan_count=0,
        max_replans=max_replans,
        plan_version=0,
        executed_steps=[],
        pending_steps=[],
        failed_steps=[],
        skipped_steps=[],
        should_replan=False,
        replan_reason=None,
        total_steps=0,
        completed_steps=0,
        progress_percentage=0.0,
        step_dependencies={},
        blocked_steps=[],
    )


def create_tree_of_thought_state(
    task_id: Optional[str] = None,
    input_text: str = "",
    branching_factor: int = 3,
    beam_width: int = 2,
    max_depth: int = 4,
    **kwargs
) -> TreeOfThoughtState:
    """
    创建思维树模式初始状态
    
    生产环境增强：
    - 参数验证 (branching_factor, beam_width, max_depth)
    - 确保参数为正整数
    - 默认值优化
    
    Args:
        task_id: 任务ID
        input_text: 输入文本
        branching_factor: 分支因子 (default: 3, min: 1)
        beam_width: 束宽度 (default: 2, min: 1)
        max_depth: 最大深度 (default: 4, min: 1)
        **kwargs: 额外的状态字段
    
    Returns:
        初始化的 TreeOfThoughtState
    """
    # 1. 参数验证
    if branching_factor < 1:
        logger.warning("Invalid branching_factor: %s, using default 3", branching_factor)
        branching_factor = 3
        
    if beam_width < 1:
        logger.warning("Invalid beam_width: %s, using default 2", beam_width)
        beam_width = 2
        
    if max_depth < 1:
        logger.warning("Invalid max_depth: %s, using default 4", max_depth)
        max_depth = 4

    # 2. 创建基础状态
    base = create_initial_state(task_id, input_text, **kwargs)
    
    # 3. 构建思维树状态
    return TreeOfThoughtState(
        **base,
        root_id="", # 将在首次执行时设置
        root_thought=None,
        current_beam=[],
        nodes={},
        branching_factor=branching_factor,
        beam_width=beam_width,
        max_depth=max_depth,
        current_depth=0,
        best_score=0.0,
        best_path=[],
        thought_scores={},
        total_nodes_generated=0,
        total_nodes_evaluated=0,
        pruned_nodes=0,
        search_history=[],
        memory_id=None,
    )


def create_workflow_state(
    task_id: Optional[str] = None,
    input_text: str = "",
    workflow_id: str = "",
    workflow_name: str = "",
    workflow_version: str = "1.0.0",
    max_loop_iterations: int = 5,
    **kwargs
) -> WorkflowState:
    """
    创建工作流模式初始状态
    
    生产环境增强：
    - 参数验证
    - 状态初始化
    
    Args:
        task_id: 任务ID
        input_text: 输入文本
        workflow_id: 工作流ID
        workflow_name: 工作流名称
        workflow_version: 工作流版本
        max_loop_iterations: 最大循环迭代次数 (default: 5)
        **kwargs: 额外的状态字段
    
    Returns:
        初始化的 WorkflowState
    """
    # 参数验证
    if max_loop_iterations < 1:
        logger.warning("Invalid max_loop_iterations: %s, using default 5", max_loop_iterations)
        max_loop_iterations = 5
        
    if not workflow_id:
        workflow_id = f"wf_{uuid.uuid4().hex[:8]}"
        
    base = create_initial_state(task_id, input_text, **kwargs)
    
    return WorkflowState(
        **base,
        workflow_id=workflow_id,
        workflow_name=workflow_name,
        workflow_version=workflow_version,
        current_step_id="",
        step_results={},
        step_status={},
        variables={},
        computed_values={},
        approval_required=False,
        approval_status=None,
        approvers=[],
        approval_history=[],
        condition_results={},
        loop_counters={},
        max_loop_iterations=max_loop_iterations,
        retry_counts={},
        error_handlers={},
    )


def create_lats_state(
    task_id: Optional[str] = None,
    input_text: str = "",
    max_simulations: int = 10,
    max_depth: int = 5,
    exploration_constant: float = 1.414,
    **kwargs
) -> LATSState:
    """
    创建 LATS (Language Agent Tree Search) 模式初始状态
    
    生产环境增强：
    - 参数验证 (max_simulations, max_depth, exploration_constant)
    - 确保参数有效性
    - 默认值优化
    
    Args:
        task_id: 任务ID
        input_text: 输入文本
        max_simulations: 最大模拟次数 (default: 10, min: 1)
        max_depth: 最大深度 (default: 5, min: 1)
        exploration_constant: UCB1 探索常数 (default: 1.414, min: 0.0)
        **kwargs: 额外的状态字段
    
    Returns:
        初始化的 LATSState
    """
    # 1. 参数验证
    if max_simulations < 1:
        logger.warning("Invalid max_simulations: %s, using default 10", max_simulations)
        max_simulations = 10
        
    if max_depth < 1:
        logger.warning("Invalid max_depth: %s, using default 5", max_depth)
        max_depth = 5
        
    if exploration_constant < 0.0:
        logger.warning("Invalid exploration_constant: %s, using default 1.414", exploration_constant)
        exploration_constant = 1.414

    # 2. 创建基础状态
    base = create_initial_state(task_id, input_text, **kwargs)
    
    # 3. 构建 LATS 状态
    return LATSState(
        **base,
        # 核心状态
        root_id="",
        nodes={},
        current_node_id="",
        
        # 参数映射
        exploration_weight=exploration_constant,
        simulation_depth=max_depth,
        max_simulations=max_simulations,
        max_depth=max_depth, # 保留冗余字段以防旧代码依赖
        exploration_constant=exploration_constant, # 保留冗余字段
        
        # 搜索状态初始化
        best_trajectory=[],
        best_reward=0.0,
        simulation_count=0,
        
        # 兼容性字段初始化
        root_node=None,
        current_node=None,
        node_children={},
        node_values={},
        node_visits={},
        selected_path=[],
        expanded_actions=[],
        simulation_result=None,
        reflections=[],
        evaluations=[],
        backprop_values={},
        best_solution=None,
        solution_score=0.0,
        solution_path=[],
        total_nodes=0,
        total_simulations=0,
        average_depth=0.0,
    )


def create_self_discover_state(
    task_id: Optional[str] = None,
    input_text: str = "",
    available_modules: Optional[Dict[str, dict]] = None,
    **kwargs
) -> SelfDiscoverState:
    """
    创建自我发现模式初始状态
    
    生产环境增强：
    - 参数验证 (available_modules)
    - 确保默认模块完整性
    - 健壮的类型检查
    
    Args:
        task_id: 任务ID
        input_text: 输入文本
        available_modules: 可用的推理模块字典 (key: module_id, value: module_info)
        **kwargs: 额外的状态字段
    
    Returns:
        初始化的 SelfDiscoverState
    """
    # 1. 默认推理模块
    default_modules = {
        "critical_thinking": {"name": "批判性思维", "description": "质疑假设，评估证据，识别偏见"},
        "step_by_step": {"name": "逐步分析", "description": "按顺序一步一步地解决问题"},
        "analogical_reasoning": {"name": "类比推理", "description": "通过与已知情况的相似性来理解新问题"},
        "decomposition": {"name": "问题分解", "description": "将复杂问题分解为更小、更易管理的部分"},
        "abstraction": {"name": "抽象思维", "description": "从具体到一般，找出核心原理"},
    }
    
    # 2. 模块处理逻辑
    modules = default_modules
    
    if available_modules is not None:
        if isinstance(available_modules, dict):
            # 验证模块格式
            validated_modules = {}
            for k, v in available_modules.items():
                if isinstance(v, dict) and "name" in v:
                    validated_modules[k] = v
                else:
                    logger.warning("Invalid module format for '%s': %s, skipping", k, v)
            
            if validated_modules:
                modules = validated_modules
            else:
                logger.warning("available_modules provided but contained no valid modules, using defaults")
        else:
            logger.warning("available_modules must be a dict, got %s. Using defaults.", type(available_modules))

    # 3. 创建基础状态
    base = create_initial_state(task_id, input_text, **kwargs)
    
    # 4. 构建 SelfDiscover 状态
    return SelfDiscoverState(
        **base,
        available_modules=modules,
        selected_modules=[],
        adapted_modules=[],
        module_scores={},
        
        # 任务分析
        task_type="unknown",
        task_keywords=[],
        task_complexity=0.0,
        
        # 推理结构
        reasoning_structure=None,
        structure_template="",
        structure_version=0,
        
        # 执行状态
        current_module=None,
        module_results={},
        execution_order=[],
        
        # 学习与输出
        learned_structures={},
        structure_effectiveness={},
        structured_output=None,
        confidence=0.0,
    )


def create_reflexion_state(
    task_id: Optional[str] = None,
    input_text: str = "",
    max_trials: int = 3,
    **kwargs
) -> ReflexionState:
    """
    创建 Reflexion 模式初始状态
    
    生产环境增强：
    - 参数验证 (max_trials)
    - 确保基础状态初始化
    - 默认值优化
    
    Args:
        task_id: 任务ID
        input_text: 输入文本
        max_trials: 最大试验次数 (default: 3, min: 1)
        **kwargs: 额外的状态字段 (透传给 create_reflection_state)
    
    Returns:
        初始化的 ReflexionState
    """
    # 1. 参数验证
    if max_trials < 1:
        logger.warning("Invalid max_trials: %s, using default 3", max_trials)
        max_trials = 3
        
    # 2. 创建基础反思状态
    # 注意：ReflexionState 继承自 ReflectionState，所以我们先初始化反思状态
    base = create_reflection_state(task_id, input_text, **kwargs)
    
    # 3. 构建 Reflexion 状态
    return ReflexionState(
        **base,
        # 经验学习
        experiences=[],
        lessons_learned=[],
        success_patterns=[],
        failure_patterns=[],
        
        # 试验跟踪
        trial_count=0,
        max_trials=max_trials,
        trial_history=[],
        
        # 细粒度反馈
        missing_details=[],
        extra_details=[],
        factual_errors=[],
        
        # 记忆集成
        memory_ids=[],
        relevant_experiences=[],
        
        # 改进跟踪
        improvement_suggestions=[],
        applied_improvements=[],
    )


def create_competitive_programming_state(
    task_id: Optional[str] = None,
    input_text: str = "",
    problem_statement: str = "",
    code_language: str = "python",
    **kwargs
) -> CompetitiveProgrammingState:
    """
    创建竞争性编程模式初始状态
    
    生产环境增强：
    - 参数验证
    - 确保必要的初始化字段
    
    Args:
        task_id: 任务ID
        input_text: 输入文本
        problem_statement: 问题描述 (如果未提供，默认使用 input_text)
        code_language: 编程语言 (default: python)
        **kwargs: 额外的状态字段
    
    Returns:
        初始化的 CompetitiveProgrammingState
    """
    if not problem_statement:
        problem_statement = input_text
        
    if not code_language:
        logger.warning("Empty code_language, using default 'python'")
        code_language = "python"

    base = create_initial_state(task_id, input_text, **kwargs)
    
    return CompetitiveProgrammingState(
        **base,
        problem_statement=problem_statement,
        problem_type="unknown",
        constraints=[],
        similar_problems=[],
        solution_templates=[],
        generated_code="",
        code_language=code_language,
        code_versions=[],
        test_cases=[],
        test_results=[],
        passed_tests=0,
        failed_tests=0,
        error_messages=[],
        debug_traces=[],
        fix_attempts=[],
        human_hints=[],
        human_approved=False,
    )


def create_web_navigation_state(
    task_id: Optional[str] = None,
    input_text: str = "",
    navigation_goal: str = "",
    start_url: str = "",
    **kwargs
) -> WebNavigationState:
    """
    创建网页导航模式初始状态
    
    生产环境增强：
    - 参数验证
    - 初始化会话 ID
    
    Args:
        task_id: 任务ID
        input_text: 输入文本
        navigation_goal: 导航目标 (如果未提供，默认使用 input_text)
        start_url: 起始 URL
        **kwargs: 额外的状态字段
    
    Returns:
        初始化的 WebNavigationState
    """
    if not navigation_goal:
        navigation_goal = input_text
        
    base = create_initial_state(task_id, input_text, **kwargs)
    
    return WebNavigationState(
        **base,
        current_url=start_url,
        page_title="",
        page_content="",
        page_elements=[],
        navigation_history=[],
        visited_urls=[start_url] if start_url else [],
        navigation_goal=navigation_goal,
        target_elements=[],
        last_action=None,
        action_history=[],
        extracted_data={},
        screenshots=[],
        session_id=f"session_{uuid.uuid4().hex[:8]}",
        cookies={},
    )


def create_data_extraction_state(
    task_id: Optional[str] = None,
    input_text: str = "",
    source_content: str = "",
    extraction_schema: Optional[Dict[str, Any]] = None,
    output_format: str = "json",
    **kwargs
) -> DataExtractionState:
    """
    创建数据提取模式初始状态
    
    生产环境增强：
    - 参数验证
    - 模式初始化
    
    Args:
        task_id: 任务ID
        input_text: 输入文本
        source_content: 源内容 (如果未提供，默认使用 input_text)
        extraction_schema: 提取模式/Schema
        output_format: 输出格式 (default: json)
        **kwargs: 额外的状态字段
    
    Returns:
        初始化的 DataExtractionState
    """
    if not source_content:
        source_content = input_text
        
    base = create_initial_state(task_id, input_text, **kwargs)
    
    return DataExtractionState(
        **base,
        source_type="unknown",
        source_content=source_content,
        source_metadata={},
        extraction_schema=extraction_schema or {},
        field_definitions=[],
        extracted_fields={},
        pending_fields=[],
        failed_fields=[],
        validation_rules={},
        validation_results={},
        transformations=[],
        normalized_data={},
        final_output=None,
        output_format=output_format,
    )


def create_state_by_type(
    state_type: str,
    task_id: Optional[str] = None,
    input_text: str = "",
    **kwargs
) -> LangGraphState:
    """
    根据类型名称创建状态实例
    
    生产环境增强：
    - 输入规范化 (自动处理大小写、连字符/下划线)
    - 健壮的类型检查与回退机制
    - 统一的工厂映射
    
    Args:
        state_type: 状态类型名称 (e.g., "multi-agent", "PlanExecute")
        task_id: 任务ID
        input_text: 输入文本
        **kwargs: 传递给具体工厂函数的额外参数
    
    Returns:
        初始化的状态字典 (TypedDict)
    """
    # 1. 规范化输入
    if not state_type:
        logger.debug("Empty state_type provided, defaulting to 'base'")
        state_type = "base"
        
    if not isinstance(state_type, str):
        logger.warning("Invalid state_type type: %s, defaulting to 'base'", type(state_type))
        state_type = "base"
        
    # 统一转换为小写并使用下划线
    normalized_type = state_type.strip().lower().replace("-", "_")
    
    # 2. 工厂映射表
    factory_map: Dict[str, Callable[..., LangGraphState]] = {
        "base": create_initial_state,
        "multi_agent": create_multi_agent_state,
        "reflection": create_reflection_state,
        "plan_execute": create_plan_execute_state,
        "tree_of_thought": create_tree_of_thought_state,
        "workflow": create_workflow_state,
        "lats": create_lats_state,
        "self_discover": create_self_discover_state,
        "reflexion": create_reflexion_state,
        "competitive_programming": create_competitive_programming_state,
        "web_navigation": create_web_navigation_state,
        "data_extraction": create_data_extraction_state,
    }
    
    # 3. 获取工厂函数
    factory = factory_map.get(normalized_type)
    
    if factory is None:
        logger.warning("Unknown state type: '%s' (normalized: '%s'), using base state.", state_type, normalized_type)
        factory = create_initial_state
        
    # 4. 创建状态
    try:
        return factory(task_id=task_id, input_text=input_text, **kwargs)
    except Exception as e:
        logger.error("Error creating state of type '%s': %s. Fallback to base state.", state_type, e)
        # 最后的安全网：回退到基础状态，避免程序崩溃
        return create_initial_state(task_id=task_id, input_text=input_text, **kwargs)
