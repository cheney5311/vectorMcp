"""
技能自动绑定

将现有 Skills 转换为 LangGraph/LangChain 工具，
实现技能到工具的自动适配。

生产环境增强：
- 监控集成：执行追踪和指标
- 工具缓存：TTL 基础的工具缓存
- 工具过滤：按类别和状态过滤
- 批量执行：并行执行多个工具
- 重试机制：指数退避重试
- 熔断支持：集成熔断器
"""

import asyncio
import logging
import time
import uuid
from typing import Any, Callable, Optional, Type

from pydantic import BaseModel, Field, create_model

# 监控模块（可选）
from common.monitoring import get_monitoring

logger = logging.getLogger(__name__)


class SkillToolBinder:
    """
    技能工具绑定器
    
    将 SkillRegistry 中的技能自动转换为 LangChain/LangGraph 工具
    
    生产环境增强：
    - 工具缓存（TTL 支持）
    - 执行统计
    - 监控集成
    - 工具过滤
    """
    
    def __init__(
        self,
        cache_ttl: float = 300.0,
        enable_monitoring: bool = True,
        default_timeout: float = 30.0,
        max_retries: int = 2
    ):
        """
        初始化绑定器
        
        Args:
            cache_ttl: 工具缓存 TTL（秒）
            enable_monitoring: 是否启用监控
            default_timeout: 默认执行超时
            max_retries: 默认最大重试次数
        """
        self._registry = None
        self._executor = None
        self._tools: dict[str, Any] = {}
        
        # 缓存配置
        self._cache_ttl = cache_ttl
        self._tools_cache_time: dict[str, float] = {}
        
        # 执行配置
        self._default_timeout = default_timeout
        self._max_retries = max_retries
        
        # 监控
        self._monitoring = get_monitoring() if enable_monitoring else None
        
        # 统计
        self._bind_count = 0
        self._bind_errors = 0
        self._execution_count = 0
        self._execution_success = 0
        self._execution_errors = 0
        self._total_execution_time = 0.0
        self._execution_times_by_skill: dict[str, list[float]] = {}
    
    def _record_metric_async(self, method: str, name: str, value: float = 1.0, labels: Optional[dict[str, str]] = None):
        """异步记录指标（非阻塞）"""
        if not self._monitoring or not self._monitoring.metrics:
            return

        async def _record():
            try:
                metric_func = getattr(self._monitoring.metrics, method, None)
                if metric_func:
                    if labels:
                        await metric_func(name, value, labels=labels)
                    else:
                        await metric_func(name, value)
            except Exception as e:
                logger.warning("Failed to record metric %s: %s", name, e)

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_record())
        except RuntimeError:
            # 如果没有运行中的事件循环（例如在同步初始化期间），我们可能需要跳过或使用其他方式
            logger.debug("Skipping metric %s (no running loop)", name)

    def _get_registry(self):
        """获取技能注册中心"""
        if self._registry is None:
            try:
                from skills.registry_production import get_skill_registry
                self._registry = get_skill_registry()
            except ImportError:
                logger.error("Skills registry module not available")
                raise
        return self._registry
    
    def _get_executor(self):
        """获取技能执行器"""
        if self._executor is None:
            try:
                from skills.executor import get_skill_executor
                self._executor = get_skill_executor()
            except ImportError:
                logger.error("Skills executor module not available")
                raise
        return self._executor
    
    async def bind_all_skills(
        self,
        categories: Optional[list[str]] = None,
        exclude_deprecated: bool = True,
        force_refresh: bool = False
    ) -> list[Any]:
        """
        绑定所有可用技能
        
        Args:
            categories: 要绑定的技能类别列表，None 表示所有
            exclude_deprecated: 是否排除已弃用的技能
            force_refresh: 是否强制刷新缓存
        
        Returns:
            LangChain 工具列表
        """
        start_time = time.time()
        span = None
        
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                operation_name="skill_binder.bind_all_skills"
            )
            if categories:
                span.add_tag("categories", ",".join(categories))
        
        try:
            registry = self._get_registry()
            skills = await registry.list_skills()
            
            # 过滤技能
            filtered_skills = []
            for skill in skills:
                # 类别过滤
                if categories:
                    skill_category = getattr(skill, 'category', None)
                    if skill_category:
                        category_value = skill_category.value if hasattr(skill_category, 'value') else str(skill_category)
                        if category_value not in categories:
                            continue
                
                # 状态过滤
                if exclude_deprecated:
                    skill_status = getattr(skill, 'status', None)
                    if skill_status:
                        status_value = skill_status.value if hasattr(skill_status, 'value') else str(skill_status)
                        if status_value == 'deprecated':
                            continue
                
                filtered_skills.append(skill)
            
            tools = []
            for skill in filtered_skills:
                skill_id = skill.skill_id
                
                # 检查缓存
                if not force_refresh and self._is_cache_valid(skill_id):
                    tools.append(self._tools[skill_id])
                    continue
                
                try:
                    tool = self._create_tool_from_skill(skill)
                    self._tools[skill_id] = tool
                    self._tools_cache_time[skill_id] = time.time()
                    tools.append(tool)
                    self._bind_count += 1
                except Exception as e:
                    self._bind_errors += 1
                    logger.warning("Failed to bind skill %s: %s", skill_id, e)
                    if self._monitoring and span:
                        span.log(f"Bind error for {skill_id}: {e}")
            
            if self._monitoring:
                self._record_metric_async(
                    "gauge_set",
                    "skill_binder_tools_count",
                    len(tools),
                    labels={"binder": "all"}
                )
            
            return tools
            
        except Exception as e:
            logger.error("Failed to bind all skills: %s", e)
            if self._monitoring:
                self._record_metric_async(
                    "counter_inc",
                    "skill_binder_bind_error_total",
                    labels={"binder": "all", "error": type(e).__name__}
                )
                if span:
                    await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
            raise
            
        finally:
            duration = time.time() - start_time
            if self._monitoring:
                self._record_metric_async(
                    "histogram_observe",
                    "skill_binder_bind_all_duration_seconds",
                    duration,
                    labels={"binder": "all"}
                )
                if span:
                    span.add_tag("tools_count", str(len(tools) if 'tools' in dir() else 0))
                    await self._monitoring.tracer.finish_span(span, status="ok")
    
    def _is_cache_valid(self, skill_id: str) -> bool:
        """检查工具缓存是否有效"""
        if skill_id not in self._tools:
            return False
        if skill_id not in self._tools_cache_time:
            return False
        cache_age = time.time() - self._tools_cache_time[skill_id]
        return cache_age < self._cache_ttl
    
    def clear_cache(self, skill_id: Optional[str] = None):
        """
        清除工具缓存
        
        Args:
            skill_id: 指定技能 ID，None 表示清除所有
        """
        if skill_id:
            self._tools.pop(skill_id, None)
            self._tools_cache_time.pop(skill_id, None)
        else:
            self._tools.clear()
            self._tools_cache_time.clear()
    
    def bind_all_skills_sync(
        self,
        categories: Optional[list[str]] = None,
        exclude_deprecated: bool = True
    ) -> list[Any]:
        """
        同步绑定所有可用技能
        
        注意：此方法内部使用异步调用，但在同步上下文中运行
        
        Args:
            categories: 要绑定的技能类别列表，None 表示所有
            exclude_deprecated: 是否排除已弃用的技能
        
        Returns:
            LangChain 工具列表
        """
        registry = self._get_registry()
        
        # 在同步方法中运行异步调用
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 如果已有事件循环在运行，返回空列表（建议使用异步版本）
                logger.warning("Event loop is running, use bind_all_skills() instead")
                return []
            skills = loop.run_until_complete(registry.list_skills())
        except RuntimeError:
            # 如果没有事件循环，创建一个新的
            skills = asyncio.run(registry.list_skills())
        
        # 过滤技能
        filtered_skills = []
        for skill in skills:
            # 类别过滤
            if categories:
                skill_category = getattr(skill, 'category', None)
                if skill_category:
                    category_value = skill_category.value if hasattr(skill_category, 'value') else str(skill_category)
                    if category_value not in categories:
                        continue
            
            # 状态过滤
            if exclude_deprecated:
                skill_status = getattr(skill, 'status', None)
                if skill_status:
                    status_value = skill_status.value if hasattr(skill_status, 'value') else str(skill_status)
                    if status_value == 'deprecated':
                        continue
            
            filtered_skills.append(skill)
        
        tools = []
        for skill in filtered_skills:
            skill_id = skill.skill_id
            
            # 检查缓存
            if self._is_cache_valid(skill_id):
                tools.append(self._tools[skill_id])
                continue
            
            try:
                tool = self._create_tool_from_skill(skill)
                self._tools[skill_id] = tool
                self._tools_cache_time[skill_id] = time.time()
                tools.append(tool)
                self._bind_count += 1
            except Exception as e:
                self._bind_errors += 1
                logger.warning("Failed to bind skill %s: %s", skill_id, e)
        
        return tools
    
    def bind_skills(self, skill_ids: list[str]) -> list[Any]:
        """
        绑定指定技能
        
        Args:
            skill_ids: 技能ID列表
        
        Returns:
            LangChain 工具列表
        """
        registry = self._get_registry()
        
        tools = []
        for skill_id in skill_ids:
            skill = registry.get_skill(skill_id)
            if skill:
                try:
                    tool = self._create_tool_from_skill(skill)
                    self._tools[skill_id] = tool
                    tools.append(tool)
                except Exception as e:
                    logger.warning("Failed to bind skill %s: %s", skill_id, e)
            else:
                logger.warning("Skill not found: %s", skill_id)
        
        return tools
    
    def _create_tool_from_skill(self, skill) -> Any:
        """
        从技能定义创建 LangChain 工具
        
        Args:
            skill: 技能定义对象
        
        Returns:
            LangChain StructuredTool
        """
        # pylint: disable=protected-access
        try:
            from langchain_core.tools import StructuredTool
        except ImportError:
            # 如果没有 langchain_core，创建简单包装
            return self._create_simple_tool(skill)
        
        executor = self._get_executor()
        skill_id = skill.skill_id
        binder = self  # 保存引用以在闭包中使用
        
        # 创建带监控的执行函数
        async def execute_skill(**kwargs) -> str:
            """执行技能并返回结果（带监控和重试）"""
            start_time = time.time()
            span = None
            
            if binder._monitoring:
                span = binder._monitoring.tracer.start_trace(
                    operation_name=f"skill_tool.{skill_id}"
                )
                span.add_tag("skill_id", skill_id)
            
            binder._execution_count += 1
            
            try:
                from skills.models import SkillRequest, SkillControlParams
                
                # 创建标准化的技能请求
                request = SkillRequest(
                    skill_id=skill_id,
                    task_id=str(uuid.uuid4()),
                    request_id=str(uuid.uuid4()),
                    params=kwargs,
                    control=SkillControlParams(
                        timeout=binder._default_timeout,
                        retry_times=binder._max_retries
                    )
                )
                
                result = await executor.execute(request)
                
                binder._execution_success += 1
                
                if hasattr(result, 'result'):
                    return str(result.result)
                return str(result)
                
            except Exception as e:
                binder._execution_errors += 1
                error_msg = f"Error executing {skill_id}: {str(e)}"
                logger.warning(error_msg)
                
                if binder._monitoring and span:
                    span.add_tag("error", str(e))
                
                return error_msg
                
            finally:
                duration = time.time() - start_time
                binder._total_execution_time += duration
                
                # 记录每个技能的执行时间
                if skill_id not in binder._execution_times_by_skill:
                    binder._execution_times_by_skill[skill_id] = []
                binder._execution_times_by_skill[skill_id].append(duration)
                # 只保留最近 100 次
                if len(binder._execution_times_by_skill[skill_id]) > 100:
                    binder._execution_times_by_skill[skill_id] = binder._execution_times_by_skill[skill_id][-100:]
                
                if binder._monitoring:
                    binder._record_metric_async(
                        "histogram_observe",
                        "skill_tool_execution_duration_seconds",
                        duration,
                        labels={"skill_id": skill_id}
                    )
                    binder._record_metric_async(
                        "counter_inc",
                        "skill_tool_execution_total",
                        labels={"skill_id": skill_id, "status": "success" if binder._execution_success else "error"}
                    )
                    if span:
                        await binder._monitoring.tracer.finish_span(span, status="ok")
        
        # 构建参数 schema
        args_schema = self._build_args_schema(skill)
        
        return StructuredTool.from_function(
            func=execute_skill,
            name=skill_id,
            description=skill.description or f"Execute skill: {skill_id}",
            args_schema=args_schema,
            coroutine=execute_skill
        )
    
    def _create_simple_tool(self, skill) -> dict:
        """
        创建简单工具包装（不依赖 langchain_core）
        
        Args:
            skill: 技能定义对象
        
        Returns:
            工具字典
        """
        # pylint: disable=protected-access
        executor = self._get_executor()
        skill_id = skill.skill_id
        binder = self
        
        async def execute(**kwargs) -> str:
            from skills.models import SkillRequest, SkillControlParams
            
            start_time = time.time()
            binder._execution_count += 1
            
            try:
                # 创建标准化的技能请求
                request = SkillRequest(
                    skill_id=skill_id,
                    task_id=str(uuid.uuid4()),
                    request_id=str(uuid.uuid4()),
                    params=kwargs,
                    control=SkillControlParams(
                        timeout=binder._default_timeout,
                        retry_times=binder._max_retries
                    )
                )
                result = await executor.execute(request)
                
                binder._execution_success += 1
                
                if hasattr(result, 'result'):
                    return str(result.result)
                return str(result)
                
            except Exception as e:
                binder._execution_errors += 1
                return f"Error executing {skill_id}: {str(e)}"
                
            finally:
                duration = time.time() - start_time
                binder._total_execution_time += duration
                
                if skill_id not in binder._execution_times_by_skill:
                    binder._execution_times_by_skill[skill_id] = []
                binder._execution_times_by_skill[skill_id].append(duration)
                if len(binder._execution_times_by_skill[skill_id]) > 100:
                    binder._execution_times_by_skill[skill_id] = binder._execution_times_by_skill[skill_id][-100:]
        
        # 获取技能元数据
        category = getattr(skill, 'category', None)
        category_value = category.value if hasattr(category, 'value') else str(category) if category else "unknown"
        
        return {
            "name": skill_id,
            "description": skill.description or f"Execute skill: {skill_id}",
            "parameters": skill.to_json_schema() if hasattr(skill, 'to_json_schema') else {},
            "execute": execute,
            "metadata": {
                "category": category_value,
                "skill_id": skill_id
            }
        }
    
    def _build_args_schema(self, skill) -> Type[BaseModel]:
        """
        构建参数 schema
        
        Args:
            skill: 技能定义对象
        
        Returns:
            Pydantic 模型类
        """
        fields = {}
        
        # 获取参数列表
        parameters = getattr(skill, 'parameters', [])
        if not parameters and hasattr(skill, 'to_json_schema'):
            # 从 JSON schema 推断
            schema = skill.to_json_schema()
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            
            for name, prop in properties.items():
                field_type = self._get_python_type(prop.get("type", "string"))
                description = prop.get("description", "")
                default = ... if name in required else prop.get("default")
                
                fields[name] = (field_type, Field(default=default, description=description))
        else:
            # 从参数定义推断
            for param in parameters:
                name = param.name if hasattr(param, 'name') else param.get('name', '')
                param_type = param.type if hasattr(param, 'type') else param.get('type', 'string')
                description = param.description if hasattr(param, 'description') else param.get('description', '')
                is_required = param.required if hasattr(param, 'required') else param.get('required', True)
                default_val = param.default if hasattr(param, 'default') else param.get('default')
                
                field_type = self._get_python_type(param_type)
                default = ... if is_required and default_val is None else default_val
                
                fields[name] = (field_type, Field(default=default, description=description))
        
        # 动态创建 Pydantic 模型
        if fields:
            return create_model(f"{skill.skill_id}Args", **fields)
        else:
            # 返回空模型
            return create_model(f"{skill.skill_id}Args")
    
    def _get_python_type(self, type_str: str) -> type:
        """
        类型字符串到 Python 类型的映射
        
        Args:
            type_str: 类型字符串
        
        Returns:
            Python 类型
        """
        type_map = {
            "string": str,
            "integer": int,
            "number": float,
            "boolean": bool,
            "array": list,
            "object": dict,
            "null": type(None),
        }
        return type_map.get(type_str.lower(), Any)
    
    def get_tool(self, skill_id: str) -> Optional[Any]:
        """
        获取已绑定的工具
        
        Args:
            skill_id: 技能ID
        
        Returns:
            LangChain 工具或 None
        """
        return self._tools.get(skill_id)
    
    def list_tools(self) -> list[str]:
        """
        列出所有已绑定的工具
        
        Returns:
            工具ID列表
        """
        return list(self._tools.keys())
    
    async def execute_batch(
        self,
        executions: list[dict],
        max_concurrent: int = 5
    ) -> list[dict]:
        """
        批量执行工具
        
        Args:
            executions: 执行列表，每项包含 {"skill_id": str, "params": dict}
            max_concurrent: 最大并发数
        
        Returns:
            执行结果列表
        """
        start_time = time.time()
        semaphore = asyncio.Semaphore(max_concurrent)
        
        if self._monitoring:
            self._record_metric_async(
                "gauge_set",
                "skill_binder_batch_size",
                len(executions)
            )
        
        async def execute_one(execution: dict) -> dict:
            skill_id = execution.get("skill_id", "")
            params = execution.get("params", {})
            
            async with semaphore:
                tool = self._tools.get(skill_id)
                if not tool:
                    return {
                        "skill_id": skill_id,
                        "success": False,
                        "error": f"Tool not found: {skill_id}"
                    }
                
                try:
                    # 调用工具
                    if hasattr(tool, 'ainvoke'):
                        result = await tool.ainvoke(params)
                    elif hasattr(tool, 'invoke'):
                        # 尝试在线程池中运行同步 invoke 以避免阻塞
                        loop = asyncio.get_running_loop()
                        result = await loop.run_in_executor(None, tool.invoke, params)
                    elif callable(tool):
                        if asyncio.iscoroutinefunction(tool):
                            result = await tool(**params)
                        else:
                            loop = asyncio.get_running_loop()
                            result = await loop.run_in_executor(None, lambda: tool(**params))
                    else:
                        # 简单工具字典
                        execute_fn = tool.get("execute")
                        if execute_fn:
                            if asyncio.iscoroutinefunction(execute_fn):
                                result = await execute_fn(**params)
                            else:
                                loop = asyncio.get_running_loop()
                                result = await loop.run_in_executor(None, lambda: execute_fn(**params))
                        else:
                            result = None
                    
                    return {
                        "skill_id": skill_id,
                        "success": True,
                        "result": result
                    }
                except Exception as e:
                    logger.warning("Batch execution failed for skill %s: %s", skill_id, e)
                    return {
                        "skill_id": skill_id,
                        "success": False,
                        "error": str(e)
                    }
        
        tasks = [execute_one(execution) for execution in executions]
        results = await asyncio.gather(*tasks)
        
        duration = time.time() - start_time
        if self._monitoring:
            self._record_metric_async(
                "histogram_observe",
                "skill_binder_batch_duration_seconds",
                duration
            )
            
        return results
    
    def get_statistics(self) -> dict:
        """
        获取绑定器统计信息
        
        Returns:
            统计信息字典
        """
        # 计算每个技能的平均执行时间
        avg_times_by_skill = {}
        for skill_id, times in self._execution_times_by_skill.items():
            if times:
                avg_times_by_skill[skill_id] = sum(times) / len(times)
        
        return {
            "tools_count": len(self._tools),
            "bind_count": self._bind_count,
            "bind_errors": self._bind_errors,
            "execution_count": self._execution_count,
            "execution_success": self._execution_success,
            "execution_errors": self._execution_errors,
            "success_rate": self._execution_success / max(self._execution_count, 1),
            "total_execution_time": self._total_execution_time,
            "avg_execution_time": self._total_execution_time / max(self._execution_count, 1),
            "avg_times_by_skill": avg_times_by_skill,
            "cache_ttl": self._cache_ttl
        }
    
    def reset_statistics(self):
        """重置统计信息"""
        self._bind_count = 0
        self._bind_errors = 0
        self._execution_count = 0
        self._execution_success = 0
        self._execution_errors = 0
        self._total_execution_time = 0.0
        self._execution_times_by_skill.clear()
    
    def health_check(self) -> dict:
        """
        健康检查
        
        Returns:
            健康状态信息
        """
        issues = []
        
        # 检查错误率
        if self._execution_count > 10:
            error_rate = self._execution_errors / self._execution_count
            if error_rate > 0.3:
                issues.append(f"High error rate: {error_rate:.2%}")
        
        # 检查绑定错误
        if self._bind_errors > 0:
            issues.append(f"Binding errors: {self._bind_errors}")
        
        # 检查注册中心和执行器可用性
        try:
            self._get_registry()
        except Exception as e:
            issues.append(f"Registry unavailable: {e}")
        
        try:
            self._get_executor()
        except Exception as e:
            issues.append(f"Executor unavailable: {e}")
        
        return {
            "healthy": len(issues) == 0,
            "issues": issues,
            "stats": self.get_statistics()
        }


# ========== 便捷函数 ==========

def create_react_agent_with_skills(
    skill_ids: Optional[list[str]] = None,
    categories: Optional[list[str]] = None,
    llm_client: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
    enable_monitoring: bool = True,
    cache_ttl: float = 300.0,
    node_timeout: float = 60.0,
    memory_system: Optional[Any] = None,
    **kwargs
) -> Any:
    """
    创建带有技能绑定的 ReAct 智能体
    
    便捷函数，将技能自动绑定为工具，并创建 ReAct 智能体
    
    Args:
        skill_ids: 要绑定的技能ID列表，None 表示绑定所有
        categories: 要绑定的技能类别列表
        llm_client: LLM客户端
        checkpointer: 检查点存储器
        enable_monitoring: 是否启用监控
        cache_ttl: 工具缓存 TTL
        node_timeout: 节点超时时间
        memory_system: 记忆系统
        **kwargs: 额外参数传递给 build_react_graph
    
    Returns:
        编译后的 LangGraph
    
    示例:
        agent = create_react_agent_with_skills(
            skill_ids=["text_summarize", "http_request"],
            llm_client=my_llm
        )
        result = await agent.ainvoke({"input": "总结这篇文章..."})
    """
    from .builder import LangGraphBuilder
    
    # 绑定技能
    binder = SkillToolBinder(
        cache_ttl=cache_ttl,
        enable_monitoring=enable_monitoring
    )
    
    if skill_ids:
        tools = binder.bind_skills(skill_ids)
    else:
        tools = binder.bind_all_skills_sync(categories=categories)
    
    logger.info("Bound %d skills as tools", len(tools))
    
    # 创建 ReAct 智能体
    builder = LangGraphBuilder(
        checkpointer=checkpointer,
        enable_monitoring=enable_monitoring,
        node_timeout=node_timeout,
        memory_system=memory_system
    )
    return builder.build_react_graph(
        llm_client=llm_client,
        enable_memory=True,
        **kwargs
    )


async def create_react_agent_with_skills_async(
    skill_ids: Optional[list[str]] = None,
    categories: Optional[list[str]] = None,
    llm_client: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
    enable_monitoring: bool = True,
    cache_ttl: float = 300.0,
    node_timeout: float = 60.0,
    memory_system: Optional[Any] = None,
    **kwargs
) -> Any:
    """
    异步创建带有技能绑定的 ReAct 智能体
    
    Args:
        skill_ids: 要绑定的技能ID列表，None 表示绑定所有
        categories: 要绑定的技能类别列表
        llm_client: LLM客户端
        checkpointer: 检查点存储器
        enable_monitoring: 是否启用监控
        cache_ttl: 工具缓存 TTL
        node_timeout: 节点超时时间
        memory_system: 记忆系统
        **kwargs: 额外参数
    
    Returns:
        编译后的 LangGraph
    """
    from .builder import LangGraphBuilder
    
    # 绑定技能
    binder = SkillToolBinder(
        cache_ttl=cache_ttl,
        enable_monitoring=enable_monitoring
    )
    
    if skill_ids:
        tools = binder.bind_skills(skill_ids)
    else:
        tools = await binder.bind_all_skills(categories=categories)
    
    logger.info("Bound %d skills as tools", len(tools))
    
    # 创建 ReAct 智能体
    builder = LangGraphBuilder(
        checkpointer=checkpointer,
        enable_monitoring=enable_monitoring,
        node_timeout=node_timeout,
        memory_system=memory_system
    )
    return builder.build_react_graph(
        llm_client=llm_client,
        enable_memory=True,
        **kwargs
    )


def get_skills_as_openai_tools(
    categories: Optional[list[str]] = None,
    exclude_deprecated: bool = True,
    enable_monitoring: bool = True
) -> list[dict]:
    """
    获取所有技能的 OpenAI 工具格式定义
    
    Args:
        categories: 要包含的技能类别，None 表示所有
        exclude_deprecated: 是否排除已弃用的技能
        enable_monitoring: 是否启用监控（在获取过程中记录）
    
    Returns:
        OpenAI 工具格式的字典列表
    """
    monitoring = get_monitoring() if enable_monitoring else None
    span = None
    
    if monitoring:
        span = monitoring.tracer.start_trace(
            operation_name="skill_binder.get_openai_tools"
        )
        if categories:
            span.add_tag("categories", ",".join(categories))
    
    try:
        from skills.registry import get_skill_registry
        registry = get_skill_registry()
        
        # 在同步函数中运行异步调用
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 如果已有事件循环在运行，返回空列表
                logger.warning("Event loop is running, use async version instead")
                if monitoring and span:
                    span.add_tag("warning", "event_loop_running")
                return []
            skills = loop.run_until_complete(registry.list_skills())
        except RuntimeError:
            # 如果没有事件循环，创建一个新的
            skills = asyncio.run(registry.list_skills())
        
        tools = []
        for skill in skills:
            # 类别过滤
            if categories:
                skill_category = getattr(skill, 'category', None)
                if skill_category:
                    category_value = skill_category.value if hasattr(skill_category, 'value') else str(skill_category)
                    if category_value not in categories:
                        continue
            
            # 状态过滤
            if exclude_deprecated:
                skill_status = getattr(skill, 'status', None)
                if skill_status:
                    status_value = skill_status.value if hasattr(skill_status, 'value') else str(skill_status)
                    if status_value == 'deprecated':
                        continue
            
            tool = {
                "type": "function",
                "function": {
                    "name": skill.skill_id,
                    "description": skill.description or f"Execute skill: {skill.skill_id}",
                    "parameters": skill.to_json_schema() if hasattr(skill, 'to_json_schema') else {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                }
            }
            tools.append(tool)
        
        if monitoring:
            # 尝试异步记录指标（在同步上下文中可能无法立即发送）
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.create_task(monitoring.metrics.gauge_set(
                        "skill_binder_openai_tools_count",
                        len(tools),
                        labels={"type": "sync"}
                    ))
            except Exception:
                pass
        
        return tools
        
    except Exception as e:
        logger.warning("Failed to get skills as OpenAI tools: %s", e)
        if monitoring and span:
            # 同步上下文中无法 await finish_span，只能尽量记录
            span.add_tag("error", str(e))
        return []
    finally:
        if monitoring and span:
            # 同步上下文中无法 await finish_span
            pass


async def get_skills_as_openai_tools_async(
    categories: Optional[list[str]] = None,
    exclude_deprecated: bool = True,
    enable_monitoring: bool = True
) -> list[dict]:
    """
    异步获取所有技能的 OpenAI 工具格式定义
    
    Args:
        categories: 要包含的技能类别，None 表示所有
        exclude_deprecated: 是否排除已弃用的技能
        enable_monitoring: 是否启用监控
    
    Returns:
        OpenAI 工具格式的字典列表
    """
    monitoring = get_monitoring() if enable_monitoring else None
    start_time = time.time()
    span = None
    
    if monitoring:
        span = monitoring.tracer.start_trace(
            operation_name="skill_binder.get_openai_tools_async"
        )
        if categories:
            span.add_tag("categories", ",".join(categories))
            
    try:
        from skills.registry import get_skill_registry
        registry = get_skill_registry()
        skills = await registry.list_skills()
        
        tools = []
        for skill in skills:
            # 类别过滤
            if categories:
                skill_category = getattr(skill, 'category', None)
                if skill_category:
                    category_value = skill_category.value if hasattr(skill_category, 'value') else str(skill_category)
                    if category_value not in categories:
                        continue
            
            # 状态过滤
            if exclude_deprecated:
                skill_status = getattr(skill, 'status', None)
                if skill_status:
                    status_value = skill_status.value if hasattr(skill_status, 'value') else str(skill_status)
                    if status_value == 'deprecated':
                        continue
            
            tool = {
                "type": "function",
                "function": {
                    "name": skill.skill_id,
                    "description": skill.description or f"Execute skill: {skill.skill_id}",
                    "parameters": skill.to_json_schema() if hasattr(skill, 'to_json_schema') else {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                }
            }
            tools.append(tool)
            
        if monitoring:
            await monitoring.metrics.gauge_set(
                "skill_binder_openai_tools_count",
                len(tools),
                labels={"type": "async"}
            )
            
        return tools
        
    except Exception as e:
        logger.warning("Failed to get skills as OpenAI tools: %s", e)
        if monitoring and span:
            await monitoring.tracer.finish_span(span, status="error", error=str(e))
        return []
    finally:
        if monitoring and span:
            duration = time.time() - start_time
            span.add_tag("duration", str(duration))
            await monitoring.tracer.finish_span(span, status="ok")
            await monitoring.metrics.histogram_observe(
                "skill_binder_get_openai_tools_duration_seconds",
                duration
            )


def create_tool_executor(
    default_timeout: float = 30.0,
    max_retries: int = 2,
    retry_delay: float = 1.0,
    enable_monitoring: bool = True
) -> Callable:
    """
    创建工具执行器函数
    
    返回一个可以执行任意技能的异步函数，带有重试和监控支持
    
    Args:
        default_timeout: 默认执行超时
        max_retries: 最大重试次数
        retry_delay: 重试延迟（秒）
        enable_monitoring: 是否启用监控
    
    Returns:
        异步执行器函数
    """
    # 获取监控实例
    monitoring = get_monitoring() if enable_monitoring else None
    
    # 统计
    stats = {
        "execution_count": 0,
        "success_count": 0,
        "error_count": 0,
        "retry_count": 0,
        "total_duration": 0.0
    }
    
    try:
        from skills.executor import get_skill_executor
        executor = get_skill_executor()
        
        async def execute_tool(
            tool_name: str,
            tool_args: dict,
            timeout: Optional[float] = None,
            retries: Optional[int] = None
        ) -> Any:
            """
            执行指定工具
            
            Args:
                tool_name: 工具/技能名称
                tool_args: 工具参数
                timeout: 自定义超时（可选）
                retries: 自定义重试次数（可选）
            
            Returns:
                执行结果
            """
            from skills.models import SkillRequest, SkillControlParams
            
            start_time = time.time()
            span = None
            
            if monitoring:
                span = monitoring.tracer.start_trace(
                    operation_name=f"tool_executor.{tool_name}"
                )
                span.add_tag("tool_name", tool_name)
            
            stats["execution_count"] += 1
            actual_timeout = timeout if timeout is not None else default_timeout
            actual_retries = retries if retries is not None else max_retries
            last_error = None
            delay = retry_delay
            
            try:
                for attempt in range(actual_retries + 1):
                    try:
                        # 创建标准化的技能请求
                        request = SkillRequest(
                            skill_id=tool_name,
                            task_id=str(uuid.uuid4()),
                            request_id=str(uuid.uuid4()),
                            params=tool_args,
                            control=SkillControlParams(
                                timeout=actual_timeout,
                                retry_times=0  # 由执行器自己处理内部重试
                            )
                        )
                        
                        # 执行带超时
                        result = await asyncio.wait_for(
                            executor.execute(request),
                            timeout=actual_timeout
                        )
                        
                        stats["success_count"] += 1
                        
                        if monitoring:
                            await monitoring.metrics.counter_inc(
                                "tool_executor_total",
                                labels={"tool_name": tool_name, "status": "success"}
                            )
                        
                        if hasattr(result, 'result'):
                            return result.result
                        return result
                        
                    except asyncio.TimeoutError:
                        last_error = TimeoutError(f"Tool {tool_name} timed out after {actual_timeout}s")
                        logger.warning(
                            "Tool %s timeout on attempt %d/%d",
                            tool_name, attempt + 1, actual_retries + 1
                        )
                        
                    except Exception as e:
                        last_error = e
                        logger.warning(
                            "Tool %s error on attempt %d/%d: %s",
                            tool_name, attempt + 1, actual_retries + 1, e
                        )
                    
                    # 重试
                    if attempt < actual_retries:
                        stats["retry_count"] += 1
                        await asyncio.sleep(delay)
                        delay *= 2  # 指数退避
                
                # 所有重试失败
                stats["error_count"] += 1
                
                if monitoring:
                    if span:
                        span.add_tag("error", str(last_error))
                        span.add_tag("attempts", str(actual_retries + 1))
                    
                    await monitoring.metrics.counter_inc(
                        "tool_executor_total",
                        labels={"tool_name": tool_name, "status": "error"}
                    )
                
                raise last_error if last_error else RuntimeError(f"Tool {tool_name} failed")
                
            finally:
                # 记录执行时间
                duration = time.time() - start_time
                stats["total_duration"] += duration
                
                if monitoring:
                    await monitoring.metrics.histogram_observe(
                        "tool_executor_duration_seconds",
                        duration,
                        labels={"tool_name": tool_name}
                    )
                    if span:
                        span.add_tag("duration", str(duration))
                        await monitoring.tracer.finish_span(span)
        
        # 添加辅助方法
        execute_tool.get_stats = lambda: dict(stats)
        execute_tool.reset_stats = lambda: stats.update({
            "execution_count": 0,
            "success_count": 0,
            "error_count": 0,
            "retry_count": 0,
            "total_duration": 0.0
        })
        
        return execute_tool
        
    except ImportError:
        logger.warning("Skills executor not available, using mock")
        
        async def mock_executor(
            tool_name: str,
            tool_args: dict,
            timeout: Optional[float] = None,  # noqa: ARG001
            retries: Optional[int] = None  # noqa: ARG001
        ) -> str:
            # timeout 和 retries 参数在 mock 中不使用，但保持接口一致
            _ = timeout, retries  # 显式标记为已使用
            stats["execution_count"] += 1
            stats["success_count"] += 1
            return f"[Mock] Executed {tool_name} with {tool_args}"
        
        mock_executor.get_stats = lambda: dict(stats)
        mock_executor.reset_stats = lambda: stats.update({
            "execution_count": 0,
            "success_count": 0,
            "error_count": 0,
            "retry_count": 0,
            "total_duration": 0.0
        })
        
        return mock_executor
