"""
人机协作模块 (Human-in-the-Loop)

实现设计文档中的人机协作能力：
1. 审批工作流
2. 反馈收集
3. 人工干预
4. 评分反馈

生产级增强：
- 监控集成：审批追踪和指标
- 通知系统：支持多种通知渠道
- 持久化：支持审批和反馈存储
- 升级机制：自动升级长时间未处理的审批
- 优先级：支持审批优先级
- 批量操作：支持批量审批
"""

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

# 监控模块（可选）
try:
    from common.monitoring import get_monitoring
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False

# HTTP 客户端（用于 webhook 通知）
try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

logger = logging.getLogger(__name__)


# ========== 优先级定义 ==========

class Priority(str, Enum):
    """优先级"""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


# ========== 通知渠道 ==========

class NotificationChannel(str, Enum):
    """通知渠道"""
    WEBHOOK = "webhook"
    LOG = "log"
    CALLBACK = "callback"


# ========== 状态定义 ==========

class ApprovalStatus(str, Enum):
    """审批状态"""
    PENDING = "pending"  # 待审批
    APPROVED = "approved"  # 已批准
    REJECTED = "rejected"  # 已拒绝
    TIMEOUT = "timeout"  # 超时
    CANCELLED = "cancelled"  # 已取消


class FeedbackType(str, Enum):
    """反馈类型"""
    ACTIVE = "active"  # 主动反馈 (Agent 请求)
    PASSIVE = "passive"  # 被动反馈 (用户发起)
    APPROVAL = "approval"  # 审批反馈
    RATING = "rating"  # 评分反馈
    CORRECTION = "correction"  # 纠正反馈


class InterventionType(str, Enum):
    """干预类型"""
    PAUSE = "pause"  # 暂停执行
    RESUME = "resume"  # 恢复执行
    MODIFY = "modify"  # 修改参数
    CANCEL = "cancel"  # 取消任务
    REDIRECT = "redirect"  # 重定向


# ========== 数据模型 ==========

@dataclass
class ApprovalRequest:
    """审批请求"""
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    title: str = ""
    description: str = ""
    context: dict = field(default_factory=dict)
    approvers: list[str] = field(default_factory=list)
    required_approvals: int = 1
    timeout: float = 3600.0  # 默认1小时
    status: ApprovalStatus = ApprovalStatus.PENDING
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    decisions: list[dict] = field(default_factory=list)
    result: Optional[dict] = None
    
    # 生产级增强字段
    priority: Priority = Priority.NORMAL
    task_id: Optional[str] = None
    agent_id: Optional[str] = None
    user_id: Optional[str] = None
    category: str = "general"
    tags: list[str] = field(default_factory=list)
    escalation_level: int = 0
    max_escalations: int = 3
    escalation_timeout: float = 1800.0  # 30分钟后升级
    last_escalation_at: Optional[datetime] = None
    notification_sent: bool = False
    reminder_count: int = 0
    webhook_url: Optional[str] = None
    callback: Optional[Callable] = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.expires_at:
            self.expires_at = self.created_at + timedelta(seconds=self.timeout)
    
    def to_dict(self) -> dict:
        """转换为字典（排除不可序列化字段）"""
        return {
            "request_id": self.request_id,
            "title": self.title,
            "description": self.description,
            "context": self.context,
            "approvers": self.approvers,
            "required_approvals": self.required_approvals,
            "timeout": self.timeout,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "decisions": self.decisions,
            "result": self.result,
            "priority": self.priority.value,
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "user_id": self.user_id,
            "category": self.category,
            "tags": self.tags,
            "escalation_level": self.escalation_level,
            "notification_sent": self.notification_sent,
            "reminder_count": self.reminder_count,
            "metadata": self.metadata
        }
    
    def needs_escalation(self) -> bool:
        """检查是否需要升级"""
        if self.status != ApprovalStatus.PENDING:
            return False
        if self.escalation_level >= self.max_escalations:
            return False
        
        check_time = self.last_escalation_at or self.created_at
        return datetime.now() > check_time + timedelta(seconds=self.escalation_timeout)


@dataclass
class Feedback:
    """反馈"""
    feedback_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    feedback_type: FeedbackType = FeedbackType.PASSIVE
    task_id: Optional[str] = None
    agent_id: Optional[str] = None
    user_id: str = ""
    content: Any = None
    rating: Optional[int] = None  # 1-5 评分
    correction: Optional[dict] = None
    metadata: dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class Intervention:
    """人工干预"""
    intervention_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    intervention_type: InterventionType = InterventionType.PAUSE
    task_id: str = ""
    user_id: str = ""
    reason: str = ""
    parameters: dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    processed: bool = False


# ========== 审批管理器 ==========

class ApprovalManager:
    """
    审批管理器
    
    生产级特性：
    - 监控集成：追踪和指标
    - 通知系统：支持 webhook 和回调
    - 升级机制：自动升级长时间未处理的请求
    - 优先级：支持请求优先级排序
    - 批量操作：支持批量审批/拒绝
    - 提醒：支持定期提醒
    """

    def __init__(
        self,
        enable_monitoring: bool = True,
        enable_escalation: bool = True,
        check_interval: float = 10.0,
        reminder_interval: float = 900.0  # 15分钟提醒一次
    ):
        self._requests: Dict[str, ApprovalRequest] = {}
        self._handlers: Dict[str, Callable] = {}
        self._notification_handlers: Dict[NotificationChannel, Callable] = {}
        self._lock = asyncio.Lock()
        
        # 配置
        self._enable_escalation = enable_escalation
        self._check_interval = check_interval
        self._reminder_interval = reminder_interval
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and enable_monitoring else None
        
        # 统计
        self._stats = {
            "total_created": 0,
            "total_approved": 0,
            "total_rejected": 0,
            "total_timeout": 0,
            "total_escalations": 0,
            "total_notifications": 0
        }

        # 启动后台任务
        self._running = True
        self._check_task = asyncio.create_task(self._background_check())

    async def _background_check(self):
        """后台检查任务：过期、升级、提醒"""
        last_reminder = time.time()
        
        while self._running:
            try:
                now = datetime.now()
                current_time = time.time()
                
                async with self._lock:
                    for request in list(self._requests.values()):
                        if request.status != ApprovalStatus.PENDING:
                            continue
                        
                        # 检查过期
                        if request.expires_at and now > request.expires_at:
                            request.status = ApprovalStatus.TIMEOUT
                            self._stats["total_timeout"] += 1
                            await self._notify_status_change(request, "timeout")
                            continue
                        
                        # 检查升级
                        if self._enable_escalation and request.needs_escalation():
                            await self._escalate_request(request)
                        
                        # 检查提醒
                        if current_time - last_reminder >= self._reminder_interval:
                            if not request.notification_sent or request.reminder_count < 3:
                                await self._send_reminder(request)
                
                # 更新提醒时间
                if current_time - last_reminder >= self._reminder_interval:
                    last_reminder = current_time
                    
            except Exception as e:
                logger.error("Background check error: %s", e)
            
            await asyncio.sleep(self._check_interval)

    async def _escalate_request(self, request: ApprovalRequest):
        """升级审批请求"""
        request.escalation_level += 1
        request.last_escalation_at = datetime.now()
        self._stats["total_escalations"] += 1
        
        logger.warning(
            "Escalating approval request %s to level %d",
            request.request_id, request.escalation_level
        )
        
        # 记录指标
        if self._monitoring:
            await self._monitoring.metrics.counter_inc(
                "approval_escalations_total",
                labels={"category": request.category, "priority": request.priority.value}
            )
        
        await self._notify_status_change(request, "escalated")

    async def _send_reminder(self, request: ApprovalRequest):
        """发送提醒"""
        request.reminder_count += 1
        
        logger.info(
            "Sending reminder for approval request %s (reminder #%d)",
            request.request_id, request.reminder_count
        )
        
        await self._notify_status_change(request, "reminder")

    async def _notify_status_change(self, request: ApprovalRequest, event: str):
        """通知状态变化"""
        self._stats["total_notifications"] += 1
        
        # Webhook 通知
        if request.webhook_url and HTTPX_AVAILABLE:
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    await client.post(
                        request.webhook_url,
                        json={
                            "event": event,
                            "request": request.to_dict()
                        }
                    )
            except Exception as e:
                logger.warning("Webhook notification failed: %s", e)
        
        # 回调通知
        if request.callback:
            try:
                if asyncio.iscoroutinefunction(request.callback):
                    await request.callback(request, event)
                else:
                    request.callback(request, event)
            except Exception as e:
                logger.warning("Callback notification failed: %s", e)
        
        # 自定义通知处理器
        for handler in self._notification_handlers.values():
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(request, event)
                else:
                    handler(request, event)
            except Exception as e:
                logger.warning("Notification handler error: %s", e)

    def register_handler(self, approval_type: str, handler: Callable):
        """注册审批处理器"""
        self._handlers[approval_type] = handler
    
    def register_notification_handler(
        self,
        channel: NotificationChannel,
        handler: Callable
    ):
        """注册通知处理器"""
        self._notification_handlers[channel] = handler

    async def create_request(
            self,
            title: str,
            description: str,
            approvers: List[str],
            context: Optional[dict] = None,
            timeout: float = 3600.0,
            required_approvals: int = 1,
            priority: Priority = Priority.NORMAL,
            task_id: Optional[str] = None,
            agent_id: Optional[str] = None,
            user_id: Optional[str] = None,
            category: str = "general",
            tags: Optional[List[str]] = None,
            webhook_url: Optional[str] = None,
            callback: Optional[Callable] = None,
            metadata: Optional[dict] = None
    ) -> ApprovalRequest:
        """
        创建审批请求
        
        Args:
            title: 标题
            description: 描述
            approvers: 审批人列表
            context: 上下文
            timeout: 超时时间
            required_approvals: 所需批准数
            priority: 优先级
            task_id: 关联任务ID
            agent_id: 关联智能体ID
            user_id: 关联用户ID
            category: 分类
            tags: 标签
            webhook_url: Webhook URL
            callback: 回调函数
            metadata: 元数据
        
        Returns:
            ApprovalRequest
        """
        request = ApprovalRequest(
            title=title,
            description=description,
            context=context or {},
            approvers=approvers,
            timeout=timeout,
            required_approvals=required_approvals,
            priority=priority,
            task_id=task_id,
            agent_id=agent_id,
            user_id=user_id,
            category=category,
            tags=tags or [],
            webhook_url=webhook_url,
            callback=callback,
            metadata=metadata or {}
        )

        async with self._lock:
            self._requests[request.request_id] = request
        
        self._stats["total_created"] += 1
        
        # 记录指标
        if self._monitoring:
            await self._monitoring.metrics.counter_inc(
                "approval_requests_total",
                labels={"category": category, "priority": priority.value, "status": "created"}
            )
        
        # 发送创建通知
        request.notification_sent = True
        await self._notify_status_change(request, "created")

        logger.info(
            "Created approval request: %s (priority=%s, category=%s)",
            request.request_id, priority.value, category
        )
        return request

    async def approve(
            self,
            request_id: str,
            approver: str,
            comments: str = ""
    ) -> bool:
        """批准请求"""
        async with self._lock:
            request = self._requests.get(request_id)
            if not request:
                return False

            if request.status != ApprovalStatus.PENDING:
                return False

            if approver not in request.approvers:
                return False

            request.decisions.append({
                "approver": approver,
                "decision": "approved",
                "comments": comments,
                "timestamp": datetime.now().isoformat()
            })

            # 检查是否达到所需批准数
            approved_count = sum(
                1 for d in request.decisions if d["decision"] == "approved"
            )
            if approved_count >= request.required_approvals:
                request.status = ApprovalStatus.APPROVED
                request.result = {"approved": True, "decisions": request.decisions}
                self._stats["total_approved"] += 1
        
        # 记录指标
        if self._monitoring:
            await self._monitoring.metrics.counter_inc(
                "approval_requests_total",
                labels={
                    "category": request.category,
                    "priority": request.priority.value,
                    "status": "approved"
                }
            )
            await self._monitoring.metrics.histogram_observe(
                "approval_response_time_seconds",
                time.time() - request.created_at.timestamp(),
                labels={"category": request.category}
            )

        logger.info("Request %s approved by %s", request_id, approver)
        
        if request.status == ApprovalStatus.APPROVED:
            await self._notify_status_change(request, "approved")
        
        return True

    async def reject(
            self,
            request_id: str,
            approver: str,
            reason: str = ""
    ) -> bool:
        """拒绝请求"""
        async with self._lock:
            request = self._requests.get(request_id)
            if not request:
                return False

            if request.status != ApprovalStatus.PENDING:
                return False

            request.decisions.append({
                "approver": approver,
                "decision": "rejected",
                "reason": reason,
                "timestamp": datetime.now().isoformat()
            })

            request.status = ApprovalStatus.REJECTED
            request.result = {
                "approved": False,
                "reason": reason,
                "decisions": request.decisions
            }
            self._stats["total_rejected"] += 1
        
        # 记录指标
        if self._monitoring:
            await self._monitoring.metrics.counter_inc(
                "approval_requests_total",
                labels={
                    "category": request.category,
                    "priority": request.priority.value,
                    "status": "rejected"
                }
            )

        logger.info("Request %s rejected by %s", request_id, approver)
        await self._notify_status_change(request, "rejected")
        return True

    async def cancel(self, request_id: str, reason: str = "") -> bool:
        """取消请求"""
        async with self._lock:
            request = self._requests.get(request_id)
            if not request:
                return False
            
            if request.status != ApprovalStatus.PENDING:
                return False
            
            request.status = ApprovalStatus.CANCELLED
            request.result = {"cancelled": True, "reason": reason}
        
        logger.info("Request %s cancelled", request_id)
        await self._notify_status_change(request, "cancelled")
        return True

    async def approve_batch(
        self,
        request_ids: List[str],
        approver: str,
        comments: str = ""
    ) -> Dict[str, bool]:
        """批量批准"""
        results = {}
        for request_id in request_ids:
            results[request_id] = await self.approve(request_id, approver, comments)
        return results

    async def reject_batch(
        self,
        request_ids: List[str],
        approver: str,
        reason: str = ""
    ) -> Dict[str, bool]:
        """批量拒绝"""
        results = {}
        for request_id in request_ids:
            results[request_id] = await self.reject(request_id, approver, reason)
        return results

    async def wait_for_approval(
            self,
            request_id: str,
            timeout: Optional[float] = None
    ) -> ApprovalRequest:
        """等待审批完成"""
        start_time = time.time()
        request = self._requests.get(request_id)

        if not request:
            raise ValueError(f"Request not found: {request_id}")

        timeout = timeout or request.timeout

        while request.status == ApprovalStatus.PENDING:
            if time.time() - start_time > timeout:
                request.status = ApprovalStatus.TIMEOUT
                self._stats["total_timeout"] += 1
                await self._notify_status_change(request, "timeout")
                break
            await asyncio.sleep(0.5)

        return request

    def get_request(self, request_id: str) -> Optional[ApprovalRequest]:
        """获取审批请求"""
        return self._requests.get(request_id)

    def list_pending(
        self,
        approver: Optional[str] = None,
        priority: Optional[Priority] = None,
        category: Optional[str] = None
    ) -> List[ApprovalRequest]:
        """
        列出待审批请求
        
        Args:
            approver: 按审批人过滤
            priority: 按优先级过滤
            category: 按分类过滤
        
        Returns:
            审批请求列表（按优先级和创建时间排序）
        """
        requests = [
            r for r in self._requests.values()
            if r.status == ApprovalStatus.PENDING
        ]

        if approver:
            requests = [r for r in requests if approver in r.approvers]
        
        if priority:
            requests = [r for r in requests if r.priority == priority]
        
        if category:
            requests = [r for r in requests if r.category == category]
        
        # 按优先级和创建时间排序
        priority_order = {
            Priority.URGENT: 0,
            Priority.HIGH: 1,
            Priority.NORMAL: 2,
            Priority.LOW: 3
        }
        requests.sort(key=lambda r: (priority_order.get(r.priority, 2), r.created_at))

        return requests

    def list_by_status(self, status: ApprovalStatus) -> List[ApprovalRequest]:
        """按状态列出请求"""
        return [r for r in self._requests.values() if r.status == status]

    def get_stats(self) -> dict:
        """获取统计信息"""
        pending_by_priority = {}
        for p in Priority:
            pending_by_priority[p.value] = len([
                r for r in self._requests.values()
                if r.status == ApprovalStatus.PENDING and r.priority == p
            ])
        
        return {
            **self._stats,
            "current_pending": len(self.list_pending()),
            "pending_by_priority": pending_by_priority,
            "total_requests": len(self._requests)
        }

    def clear_completed(self, older_than_hours: int = 24) -> int:
        """清理已完成的请求"""
        cutoff = datetime.now() - timedelta(hours=older_than_hours)
        to_remove = []
        
        for request_id, request in self._requests.items():
            if request.status != ApprovalStatus.PENDING and request.created_at < cutoff:
                to_remove.append(request_id)
        
        for request_id in to_remove:
            del self._requests[request_id]
        
        return len(to_remove)

    def list_all(self) -> List[ApprovalRequest]:
        """获取所有请求"""
        return list(self._requests.values())

    async def close(self):
        """关闭"""
        self._running = False
        if self._check_task:
            self._check_task.cancel()
            try:
                await self._check_task
            except asyncio.CancelledError:
                pass


# ========== 反馈收集器 ==========

class FeedbackCollector:
    """
    反馈收集器
    
    生产级特性：
    - 监控集成：追踪和指标
    - 分析功能：评分分布、趋势分析
    - 导出功能：支持导出反馈数据
    - 存储限制：支持最大存储限制
    """

    def __init__(
        self,
        enable_monitoring: bool = True,
        max_feedbacks: int = 10000
    ):
        self._feedbacks: List[Feedback] = []
        self._callbacks: Dict[FeedbackType, List[Callable]] = {}
        self._lock = asyncio.Lock()
        
        # 配置
        self._max_feedbacks = max_feedbacks
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and enable_monitoring else None
        
        # 统计缓存
        self._rating_cache: Dict[str, List[int]] = {}  # task_id -> ratings
        self._last_analysis_time: Optional[float] = None

    def on_feedback(self, feedback_type: FeedbackType, callback: Callable):
        """注册反馈回调"""
        if feedback_type not in self._callbacks:
            self._callbacks[feedback_type] = []
        self._callbacks[feedback_type].append(callback)

    async def submit(self, feedback: Feedback):
        """提交反馈"""
        async with self._lock:
            self._feedbacks.append(feedback)
            
            # 限制存储数量
            if len(self._feedbacks) > self._max_feedbacks:
                self._feedbacks = self._feedbacks[-self._max_feedbacks:]
            
            # 更新评分缓存
            if feedback.feedback_type == FeedbackType.RATING and feedback.rating:
                task_key = feedback.task_id or "global"
                if task_key not in self._rating_cache:
                    self._rating_cache[task_key] = []
                self._rating_cache[task_key].append(feedback.rating)
        
        # 记录指标
        if self._monitoring:
            await self._monitoring.metrics.counter_inc(
                "feedback_total",
                labels={"type": feedback.feedback_type.value}
            )
            if feedback.rating:
                await self._monitoring.metrics.histogram_observe(
                    "feedback_rating",
                    feedback.rating,
                    labels={"task_id": feedback.task_id or "unknown"}
                )

        # 触发回调
        for callback in self._callbacks.get(feedback.feedback_type, []):
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(feedback)
                else:
                    callback(feedback)
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.error("Feedback callback error: %s", e)

        logger.info("Feedback submitted: %s (%s)",
                    feedback.feedback_id, feedback.feedback_type.value)

    async def submit_rating(
            self,
            task_id: str,
            user_id: str,
            rating: int,
            comments: str = "",
            agent_id: Optional[str] = None,
            metadata: Optional[dict] = None
    ) -> Feedback:
        """提交评分"""
        feedback = Feedback(
            feedback_type=FeedbackType.RATING,
            task_id=task_id,
            user_id=user_id,
            agent_id=agent_id,
            rating=max(1, min(5, rating)),  # 限制 1-5
            content=comments,
            metadata=metadata or {}
        )
        await self.submit(feedback)
        return feedback

    async def submit_correction(
            self,
            task_id: str,
            user_id: str,
            original: Any,
            corrected: Any,
            explanation: str = "",
            agent_id: Optional[str] = None
    ) -> Feedback:
        """提交纠正"""
        feedback = Feedback(
            feedback_type=FeedbackType.CORRECTION,
            task_id=task_id,
            user_id=user_id,
            agent_id=agent_id,
            correction={
                "original": original,
                "corrected": corrected,
                "explanation": explanation
            }
        )
        await self.submit(feedback)
        return feedback

    async def submit_general(
        self,
        feedback_type: FeedbackType,
        content: Any,
        user_id: str,
        task_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        metadata: Optional[dict] = None
    ) -> Feedback:
        """提交通用反馈"""
        feedback = Feedback(
            feedback_type=feedback_type,
            task_id=task_id,
            user_id=user_id,
            agent_id=agent_id,
            content=content,
            metadata=metadata or {}
        )
        await self.submit(feedback)
        return feedback

    def get_feedbacks(
            self,
            task_id: Optional[str] = None,
            agent_id: Optional[str] = None,
            user_id: Optional[str] = None,
            feedback_type: Optional[FeedbackType] = None,
            start_time: Optional[datetime] = None,
            end_time: Optional[datetime] = None,
            limit: int = 100
    ) -> List[Feedback]:
        """
        获取反馈
        
        Args:
            task_id: 按任务ID过滤
            agent_id: 按智能体ID过滤
            user_id: 按用户ID过滤
            feedback_type: 按反馈类型过滤
            start_time: 开始时间
            end_time: 结束时间
            limit: 返回数量限制
        
        Returns:
            反馈列表
        """
        feedbacks = list(self._feedbacks)

        if task_id:
            feedbacks = [f for f in feedbacks if f.task_id == task_id]
        
        if agent_id:
            feedbacks = [f for f in feedbacks if f.agent_id == agent_id]
        
        if user_id:
            feedbacks = [f for f in feedbacks if f.user_id == user_id]

        if feedback_type:
            feedbacks = [f for f in feedbacks if f.feedback_type == feedback_type]
        
        if start_time:
            feedbacks = [f for f in feedbacks if f.timestamp >= start_time]
        
        if end_time:
            feedbacks = [f for f in feedbacks if f.timestamp <= end_time]

        return feedbacks[-limit:]

    @property
    def count(self) -> int:
        """反馈总数"""
        return len(self._feedbacks)

    def count_by_type(self) -> Dict[str, int]:
        """按类型统计反馈数量"""
        counts = {}
        for ft in FeedbackType:
            counts[ft.value] = len([
                f for f in self._feedbacks if f.feedback_type == ft
            ])
        return counts

    def get_average_rating(
        self,
        task_id: Optional[str] = None,
        agent_id: Optional[str] = None
    ) -> Optional[float]:
        """获取平均评分"""
        ratings = [
            f.rating for f in self._feedbacks
            if f.feedback_type == FeedbackType.RATING
               and f.rating is not None
               and (task_id is None or f.task_id == task_id)
               and (agent_id is None or f.agent_id == agent_id)
        ]

        if not ratings:
            return None

        return round(sum(ratings) / len(ratings), 2)

    def get_rating_distribution(
        self,
        task_id: Optional[str] = None,
        agent_id: Optional[str] = None
    ) -> Dict[int, int]:
        """
        获取评分分布
        
        Returns:
            {1: count, 2: count, 3: count, 4: count, 5: count}
        """
        distribution = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        
        for f in self._feedbacks:
            if f.feedback_type != FeedbackType.RATING or f.rating is None:
                continue
            if task_id and f.task_id != task_id:
                continue
            if agent_id and f.agent_id != agent_id:
                continue
            distribution[f.rating] = distribution.get(f.rating, 0) + 1
        
        return distribution

    def get_correction_summary(
        self,
        task_id: Optional[str] = None,
        limit: int = 10
    ) -> List[dict]:
        """获取纠正摘要"""
        corrections = [
            f for f in self._feedbacks
            if f.feedback_type == FeedbackType.CORRECTION
               and (task_id is None or f.task_id == task_id)
        ]
        
        return [
            {
                "feedback_id": f.feedback_id,
                "task_id": f.task_id,
                "user_id": f.user_id,
                "correction": f.correction,
                "timestamp": f.timestamp.isoformat()
            }
            for f in corrections[-limit:]
        ]

    def analyze_trends(
        self,
        days: int = 7
    ) -> Dict[str, Any]:
        """
        分析反馈趋势
        
        Args:
            days: 分析天数
        
        Returns:
            趋势分析结果
        """
        cutoff = datetime.now() - timedelta(days=days)
        recent = [f for f in self._feedbacks if f.timestamp >= cutoff]
        
        # 按天统计
        daily_counts: Dict[str, Dict[str, int]] = {}
        daily_ratings: Dict[str, List[int]] = {}
        
        for f in recent:
            day_key = f.timestamp.strftime("%Y-%m-%d")
            if day_key not in daily_counts:
                daily_counts[day_key] = {}
            
            fb_type = f.feedback_type.value
            daily_counts[day_key][fb_type] = daily_counts[day_key].get(fb_type, 0) + 1
            
            if f.feedback_type == FeedbackType.RATING and f.rating:
                if day_key not in daily_ratings:
                    daily_ratings[day_key] = []
                daily_ratings[day_key].append(f.rating)
        
        # 计算日均评分
        daily_avg_ratings = {
            day: round(sum(ratings) / len(ratings), 2)
            for day, ratings in daily_ratings.items()
        }
        
        return {
            "period_days": days,
            "total_feedbacks": len(recent),
            "daily_counts": daily_counts,
            "daily_avg_ratings": daily_avg_ratings,
            "overall_avg_rating": self.get_average_rating()
        }

    def export_feedbacks(
        self,
        feedback_type: Optional[FeedbackType] = None,
        format_type: str = "json"
    ) -> str:
        """
        导出反馈数据
        
        Args:
            feedback_type: 按类型过滤
            format_type: 导出格式 ("json")
        
        Returns:
            导出的数据字符串
        """
        feedbacks = self._feedbacks
        if feedback_type:
            feedbacks = [f for f in feedbacks if f.feedback_type == feedback_type]
        
        data = []
        for f in feedbacks:
            item = {
                "feedback_id": f.feedback_id,
                "feedback_type": f.feedback_type.value,
                "task_id": f.task_id,
                "agent_id": f.agent_id,
                "user_id": f.user_id,
                "rating": f.rating,
                "content": f.content,
                "correction": f.correction,
                "timestamp": f.timestamp.isoformat()
            }
            data.append(item)
        
        if format_type == "json":
            return json.dumps(data, ensure_ascii=False, indent=2)
        
        return json.dumps(data, ensure_ascii=False)

    def clear(self, older_than_days: Optional[int] = None) -> int:
        """
        清理反馈
        
        Args:
            older_than_days: 清理指定天数之前的反馈，None 则清理全部
        
        Returns:
            清理的数量
        """
        if older_than_days is None:
            count = len(self._feedbacks)
            self._feedbacks.clear()
            self._rating_cache.clear()
            return count
        
        cutoff = datetime.now() - timedelta(days=older_than_days)
        original_count = len(self._feedbacks)
        self._feedbacks = [f for f in self._feedbacks if f.timestamp >= cutoff]
        
        # 重建评分缓存
        self._rating_cache.clear()
        for f in self._feedbacks:
            if f.feedback_type == FeedbackType.RATING and f.rating:
                task_key = f.task_id or "global"
                if task_key not in self._rating_cache:
                    self._rating_cache[task_key] = []
                self._rating_cache[task_key].append(f.rating)
        
        return original_count - len(self._feedbacks)


# ========== 干预处理器 ==========

class InterventionHandler:
    """
    人工干预处理器
    
    生产级特性：
    - 监控集成：追踪和指标
    - 干预历史：记录所有干预操作
    - 批量干预：支持批量操作
    - 干预验证：支持干预权限验证
    """

    def __init__(self, enable_monitoring: bool = True):
        self._interventions: Dict[str, Intervention] = {}
        self._task_states: Dict[str, str] = {}  # task_id -> state
        self._task_history: Dict[str, List[Intervention]] = {}  # task_id -> interventions
        self._handlers: Dict[InterventionType, Callable] = {}
        self._validators: Dict[InterventionType, Callable] = {}
        self._lock = asyncio.Lock()
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and enable_monitoring else None
        
        # 统计
        self._stats = {
            "total_interventions": 0,
            "by_type": {t.value: 0 for t in InterventionType}
        }

    def register_handler(
            self,
            intervention_type: InterventionType,
            handler: Callable
    ):
        """注册干预处理器"""
        self._handlers[intervention_type] = handler
    
    def register_validator(
        self,
        intervention_type: InterventionType,
        validator: Callable
    ):
        """
        注册干预验证器
        
        Args:
            intervention_type: 干预类型
            validator: 验证函数，返回 (bool, error_msg)
        """
        self._validators[intervention_type] = validator

    async def intervene(
            self,
            task_id: str,
            intervention_type: InterventionType,
            user_id: str,
            reason: str = "",
            parameters: Optional[dict] = None,
            validate: bool = True
    ) -> Intervention:
        """
        执行干预
        
        Args:
            task_id: 任务ID
            intervention_type: 干预类型
            user_id: 用户ID
            reason: 原因
            parameters: 参数
            validate: 是否验证
        
        Returns:
            Intervention
        """
        # 验证
        if validate and intervention_type in self._validators:
            validator = self._validators[intervention_type]
            try:
                if asyncio.iscoroutinefunction(validator):
                    valid, error = await validator(task_id, user_id, parameters)
                else:
                    valid, error = validator(task_id, user_id, parameters)
                
                if not valid:
                    logger.warning(
                        "Intervention validation failed for task %s: %s",
                        task_id, error
                    )
                    # 返回未处理的干预
                    return Intervention(
                        intervention_type=intervention_type,
                        task_id=task_id,
                        user_id=user_id,
                        reason=f"Validation failed: {error}",
                        processed=False
                    )
            except Exception as e:
                logger.error("Intervention validator error: %s", e)
        
        intervention = Intervention(
            intervention_type=intervention_type,
            task_id=task_id,
            user_id=user_id,
            reason=reason,
            parameters=parameters or {}
        )

        async with self._lock:
            self._interventions[intervention.intervention_id] = intervention
            
            # 记录历史
            if task_id not in self._task_history:
                self._task_history[task_id] = []
            self._task_history[task_id].append(intervention)

            # 更新任务状态
            if intervention_type == InterventionType.PAUSE:
                self._task_states[task_id] = "paused"
            elif intervention_type == InterventionType.RESUME:
                self._task_states[task_id] = "running"
            elif intervention_type == InterventionType.CANCEL:
                self._task_states[task_id] = "cancelled"
            elif intervention_type == InterventionType.REDIRECT:
                self._task_states[task_id] = "redirected"
            
            # 更新统计
            self._stats["total_interventions"] += 1
            self._stats["by_type"][intervention_type.value] += 1

        # 记录指标
        if self._monitoring:
            await self._monitoring.metrics.counter_inc(
                "interventions_total",
                labels={"type": intervention_type.value}
            )

        # 调用处理器
        handler = self._handlers.get(intervention_type)
        if handler:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(intervention)
                else:
                    handler(intervention)
                intervention.processed = True
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.error("Intervention handler error: %s", e)

        logger.info("Intervention executed: %s for task %s by user %s",
                    intervention_type.value, task_id, user_id)
        return intervention

    async def pause_task(self, task_id: str, user_id: str, reason: str = "") -> Intervention:
        """暂停任务"""
        return await self.intervene(
            task_id, InterventionType.PAUSE, user_id, reason
        )

    async def resume_task(self, task_id: str, user_id: str) -> Intervention:
        """恢复任务"""
        return await self.intervene(
            task_id, InterventionType.RESUME, user_id
        )

    async def cancel_task(self, task_id: str, user_id: str, reason: str = "") -> Intervention:
        """取消任务"""
        return await self.intervene(
            task_id, InterventionType.CANCEL, user_id, reason
        )

    async def modify_task(
            self,
            task_id: str,
            user_id: str,
            modifications: dict
    ) -> Intervention:
        """修改任务"""
        return await self.intervene(
            task_id, InterventionType.MODIFY, user_id,
            parameters=modifications
        )

    async def redirect_task(
        self,
        task_id: str,
        user_id: str,
        target: str,
        reason: str = ""
    ) -> Intervention:
        """重定向任务"""
        return await self.intervene(
            task_id, InterventionType.REDIRECT, user_id, reason,
            parameters={"target": target}
        )

    async def batch_intervene(
        self,
        task_ids: List[str],
        intervention_type: InterventionType,
        user_id: str,
        reason: str = ""
    ) -> Dict[str, Intervention]:
        """批量干预"""
        results = {}
        for task_id in task_ids:
            results[task_id] = await self.intervene(
                task_id, intervention_type, user_id, reason
            )
        return results

    def get_task_state(self, task_id: str) -> str:
        """获取任务状态"""
        return self._task_states.get(task_id, "unknown")

    def is_paused(self, task_id: str) -> bool:
        """检查任务是否暂停"""
        return self._task_states.get(task_id) == "paused"

    def is_cancelled(self, task_id: str) -> bool:
        """检查任务是否取消"""
        return self._task_states.get(task_id) == "cancelled"

    def get_task_history(self, task_id: str) -> List[Intervention]:
        """获取任务干预历史"""
        return self._task_history.get(task_id, [])

    def get_intervention(self, intervention_id: str) -> Optional[Intervention]:
        """获取干预记录"""
        return self._interventions.get(intervention_id)

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            **self._stats,
            "active_paused": len([
                t for t, s in self._task_states.items() if s == "paused"
            ]),
            "active_cancelled": len([
                t for t, s in self._task_states.items() if s == "cancelled"
            ])
        }

    def clear_task_state(self, task_id: str):
        """清除任务状态"""
        self._task_states.pop(task_id, None)
        self._task_history.pop(task_id, None)

    def list_all(self) -> List[Intervention]:
        """获取所有干预记录"""
        return list(self._interventions.values())


# ========== 人机协作系统 ==========

class HumanInTheLoop:
    """
    人机协作系统

    整合审批、反馈、干预功能
    
    生产级特性：
    - 统一入口：整合所有人机协作功能
    - 健康检查：监控系统健康状态
    - 详细统计：全面的统计信息
    - 配置管理：支持动态配置
    """

    def __init__(
        self,
        enable_monitoring: bool = True,
        enable_escalation: bool = True,
        approval_check_interval: float = 10.0,
        max_feedbacks: int = 10000
    ):
        """
        初始化人机协作系统
        
        Args:
            enable_monitoring: 启用监控
            enable_escalation: 启用升级机制
            approval_check_interval: 审批检查间隔
            max_feedbacks: 最大反馈存储数
        """
        self.approvals = ApprovalManager(
            enable_monitoring=enable_monitoring,
            enable_escalation=enable_escalation,
            check_interval=approval_check_interval
        )
        self.feedbacks = FeedbackCollector(
            enable_monitoring=enable_monitoring,
            max_feedbacks=max_feedbacks
        )
        self.interventions = InterventionHandler(
            enable_monitoring=enable_monitoring
        )
        self._confirmation_handlers: Dict[str, Callable] = {}
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and enable_monitoring else None
        
        # 启动时间
        self._start_time = datetime.now()

        logger.info("Human-in-the-Loop system initialized")

    # ========== 主动确认 ==========

    async def request_confirmation(
            self,
            message: str,
            context: Optional[dict] = None,
            timeout: float = 60.0,
            priority: Priority = Priority.NORMAL
    ) -> bool:
        """
        请求用户确认

        用于智能体主动请求用户确认操作
        
        Args:
            message: 确认消息
            context: 上下文
            timeout: 超时时间
            priority: 优先级
        
        Returns:
            是否确认
        """
        request = await self.approvals.create_request(
            title="确认请求",
            description=message,
            approvers=["user"],
            context=context or {},
            timeout=timeout,
            required_approvals=1,
            priority=priority,
            category="confirmation"
        )

        result = await self.approvals.wait_for_approval(request.request_id, timeout)
        return result.status == ApprovalStatus.APPROVED

    # ========== 敏感操作审批 ==========

    async def request_approval(
            self,
            operation: str,
            details: dict,
            approvers: Optional[List[str]] = None,
            timeout: float = 3600.0,
            priority: Priority = Priority.NORMAL,
            task_id: Optional[str] = None,
            agent_id: Optional[str] = None,
            category: str = "operation",
            webhook_url: Optional[str] = None
    ) -> ApprovalRequest:
        """
        请求操作审批

        用于敏感操作的审批流程
        
        Args:
            operation: 操作名称
            details: 详情
            approvers: 审批人列表
            timeout: 超时时间
            priority: 优先级
            task_id: 任务ID
            agent_id: 智能体ID
            category: 分类
            webhook_url: Webhook URL
        
        Returns:
            ApprovalRequest
        """
        return await self.approvals.create_request(
            title=f"操作审批: {operation}",
            description=f"请审批以下操作:\n\n{operation}\n\n详情: {json.dumps(details, ensure_ascii=False, indent=2)}",
            approvers=approvers or ["admin"],
            context={"operation": operation, "details": details},
            timeout=timeout,
            priority=priority,
            task_id=task_id,
            agent_id=agent_id,
            category=category,
            webhook_url=webhook_url
        )

    async def approve_operation(
        self,
        request_id: str,
        approver: str,
        comments: str = ""
    ) -> bool:
        """批准操作"""
        return await self.approvals.approve(request_id, approver, comments)

    async def reject_operation(
        self,
        request_id: str,
        approver: str,
        reason: str = ""
    ) -> bool:
        """拒绝操作"""
        return await self.approvals.reject(request_id, approver, reason)

    # ========== 评分与反馈 ==========

    async def collect_rating(
            self,
            task_id: str,
            user_id: str,
            rating: int,
            comments: str = "",
            agent_id: Optional[str] = None
    ) -> Feedback:
        """收集评分"""
        return await self.feedbacks.submit_rating(
            task_id, user_id, rating, comments, agent_id
        )

    async def collect_correction(
            self,
            task_id: str,
            user_id: str,
            original: Any,
            corrected: Any,
            explanation: str = "",
            agent_id: Optional[str] = None
    ) -> Feedback:
        """收集纠正"""
        return await self.feedbacks.submit_correction(
            task_id, user_id, original, corrected, explanation, agent_id
        )

    async def collect_feedback(
        self,
        feedback_type: FeedbackType,
        content: Any,
        user_id: str,
        task_id: Optional[str] = None,
        agent_id: Optional[str] = None
    ) -> Feedback:
        """收集通用反馈"""
        return await self.feedbacks.submit_general(
            feedback_type, content, user_id, task_id, agent_id
        )

    # ========== 人工干预 ==========

    async def pause(self, task_id: str, user_id: str, reason: str = "") -> Intervention:
        """暂停任务"""
        return await self.interventions.pause_task(task_id, user_id, reason)

    async def resume(self, task_id: str, user_id: str) -> Intervention:
        """恢复任务"""
        return await self.interventions.resume_task(task_id, user_id)

    async def cancel(self, task_id: str, user_id: str, reason: str = "") -> Intervention:
        """取消任务"""
        return await self.interventions.cancel_task(task_id, user_id, reason)

    async def modify(
        self,
        task_id: str,
        user_id: str,
        modifications: dict
    ) -> Intervention:
        """修改任务"""
        return await self.interventions.modify_task(task_id, user_id, modifications)

    async def redirect(
        self,
        task_id: str,
        user_id: str,
        target: str,
        reason: str = ""
    ) -> Intervention:
        """重定向任务"""
        return await self.interventions.redirect_task(task_id, user_id, target, reason)

    def should_pause(self, task_id: str) -> bool:
        """检查是否应该暂停"""
        return self.interventions.is_paused(task_id)

    def should_cancel(self, task_id: str) -> bool:
        """检查是否应该取消"""
        return self.interventions.is_cancelled(task_id)

    def get_task_state(self, task_id: str) -> str:
        """获取任务干预状态"""
        return self.interventions.get_task_state(task_id)

    # ========== 统计和健康检查 ==========

    def get_stats(self) -> dict:
        """获取综合统计"""
        approval_stats = self.approvals.get_stats()
        feedback_trends = self.feedbacks.analyze_trends(days=7)
        intervention_stats = self.interventions.get_stats()
        
        return {
            "uptime_seconds": (datetime.now() - self._start_time).total_seconds(),
            "approvals": {
                "pending": approval_stats["current_pending"],
                "pending_by_priority": approval_stats["pending_by_priority"],
                "total_created": approval_stats["total_created"],
                "total_approved": approval_stats["total_approved"],
                "total_rejected": approval_stats["total_rejected"],
                "total_timeout": approval_stats["total_timeout"],
                "total_escalations": approval_stats["total_escalations"]
            },
            "feedbacks": {
                "total": self.feedbacks.count,
                "by_type": self.feedbacks.count_by_type(),
                "average_rating": self.feedbacks.get_average_rating(),
                "rating_distribution": self.feedbacks.get_rating_distribution(),
                "trend_7d": feedback_trends
            },
            "interventions": {
                "total": intervention_stats["total_interventions"],
                "by_type": intervention_stats["by_type"],
                "active_paused": intervention_stats["active_paused"],
                "active_cancelled": intervention_stats["active_cancelled"]
            }
        }

    def health_check(self) -> dict:
        """
        健康检查
        
        Returns:
            {
                "healthy": bool,
                "status": str,
                "issues": list,
                "details": dict
            }
        """
        issues = []
        
        # 检查待审批请求
        pending = self.approvals.list_pending()
        urgent_pending = [r for r in pending if r.priority == Priority.URGENT]
        if len(urgent_pending) > 5:
            issues.append(f"Too many urgent pending approvals: {len(urgent_pending)}")
        
        # 检查长时间未处理的请求
        now = datetime.now()
        old_pending = [
            r for r in pending
            if (now - r.created_at).total_seconds() > 3600
        ]
        if old_pending:
            issues.append(f"Approvals pending for over 1 hour: {len(old_pending)}")
        
        # 检查低评分趋势
        avg_rating = self.feedbacks.get_average_rating()
        if avg_rating and avg_rating < 3.0:
            issues.append(f"Low average rating: {avg_rating}")
        
        healthy = len(issues) == 0
        status = "healthy" if healthy else "degraded"
        
        return {
            "healthy": healthy,
            "status": status,
            "issues": issues,
            "details": {
                "pending_approvals": len(pending),
                "urgent_pending": len(urgent_pending),
                "old_pending": len(old_pending),
                "average_rating": avg_rating,
                "total_feedbacks": self.feedbacks.count,
                "uptime_seconds": (datetime.now() - self._start_time).total_seconds()
            }
        }

    # ========== 清理和维护 ==========

    def cleanup(
        self,
        approval_hours: int = 24,
        feedback_days: int = 30
    ) -> dict:
        """
        清理过期数据
        
        Args:
            approval_hours: 清理指定小时前已完成的审批
            feedback_days: 清理指定天数前的反馈
        
        Returns:
            清理统计
        """
        approvals_cleared = self.approvals.clear_completed(older_than_hours=approval_hours)
        feedbacks_cleared = self.feedbacks.clear(older_than_days=feedback_days)
        
        logger.info(
            "Cleanup completed: %d approvals, %d feedbacks cleared",
            approvals_cleared, feedbacks_cleared
        )
        
        return {
            "approvals_cleared": approvals_cleared,
            "feedbacks_cleared": feedbacks_cleared
        }

    def export_data(self, data_type: str = "all") -> dict:
        """
        导出数据
        
        Args:
            data_type: "approvals", "feedbacks", "interventions", "all"
        
        Returns:
            导出的数据
        """
        result = {}
        
        if data_type in ("approvals", "all"):
            result["approvals"] = [
                r.to_dict() for r in self.approvals.list_all()
            ]
        
        if data_type in ("feedbacks", "all"):
            result["feedbacks"] = json.loads(self.feedbacks.export_feedbacks())
        
        if data_type in ("interventions", "all"):
            result["interventions"] = [
                {
                    "intervention_id": i.intervention_id,
                    "intervention_type": i.intervention_type.value,
                    "task_id": i.task_id,
                    "user_id": i.user_id,
                    "reason": i.reason,
                    "parameters": i.parameters,
                    "timestamp": i.timestamp.isoformat(),
                    "processed": i.processed
                }
                for i in self.interventions.list_all()
            ]
        
        return result

    async def close(self):
        """关闭"""
        await self.approvals.close()
        logger.info("Human-in-the-Loop system closed")


# ========== 全局实例 ==========

_hitl: Optional[HumanInTheLoop] = None


def get_human_loop() -> HumanInTheLoop:
    """获取人机协作系统"""
    global _hitl  # pylint: disable=global-statement
    if _hitl is None:
        _hitl = HumanInTheLoop()
    return _hitl
