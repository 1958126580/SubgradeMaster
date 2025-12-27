"""
预警通知模块
============

本模块提供预警通知功能，支持多种通知渠道。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional
import queue
import threading
import json
import urllib.request
import urllib.error
from loguru import logger

from subgrade_master.modules.risk_warning.models import (
    RiskLevel,
    RiskCategory,
    NotificationType,
    NotificationConfig,
    NotificationRecord,
    WarningEvent,
)


class NotificationChannel(ABC):
    """
    通知渠道抽象基类

    定义通知渠道的接口。

    方法:
        send: 发送通知
        validate_config: 验证配置
    """

    @abstractmethod
    def send(
        self,
        event: WarningEvent,
        recipient: str,
        message: str
    ) -> NotificationRecord:
        """
        发送通知

        参数:
            event: 预警事件
            recipient: 接收者
            message: 消息内容

        返回:
            NotificationRecord: 通知记录
        """
        pass

    @abstractmethod
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        验证配置

        参数:
            config: 配置字典

        返回:
            是否有效
        """
        pass


class EmailChannel(NotificationChannel):
    """
    邮件通知渠道

    通过SMTP发送邮件通知。

    注意:
        实际使用时需要配置SMTP服务器信息。
    """

    def __init__(
        self,
        smtp_host: str = "",
        smtp_port: int = 587,
        username: str = "",
        password: str = "",
        sender: str = "",
        use_tls: bool = True
    ):
        """
        初始化邮件渠道

        参数:
            smtp_host: SMTP服务器地址
            smtp_port: SMTP端口
            username: 用户名
            password: 密码
            sender: 发送者邮箱
            use_tls: 是否使用TLS
        """
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.username = username
        self.password = password
        self.sender = sender
        self.use_tls = use_tls

    def send(
        self,
        event: WarningEvent,
        recipient: str,
        message: str
    ) -> NotificationRecord:
        """发送邮件通知"""
        record_id = f"NR{datetime.now().strftime('%Y%m%d%H%M%S%f')}"

        try:
            if not self.smtp_host:
                # 模拟发送（用于测试）
                logger.info(f"[模拟邮件] 收件人: {recipient}, 消息: {message[:50]}...")
                return NotificationRecord(
                    record_id=record_id,
                    event_id=event.event_id,
                    notification_type=NotificationType.EMAIL,
                    recipient=recipient,
                    message=message,
                    success=True
                )

            # 实际邮件发送逻辑
            import smtplib
            from email.mime.text import MIMEText
            from email.mime.multipart import MIMEMultipart

            msg = MIMEMultipart()
            msg['From'] = self.sender
            msg['To'] = recipient
            msg['Subject'] = f"[{event.level.value.upper()}] 路基监测预警通知"

            msg.attach(MIMEText(message, 'plain', 'utf-8'))

            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                if self.use_tls:
                    server.starttls()
                if self.username and self.password:
                    server.login(self.username, self.password)
                server.send_message(msg)

            logger.info(f"邮件已发送: {recipient}")

            return NotificationRecord(
                record_id=record_id,
                event_id=event.event_id,
                notification_type=NotificationType.EMAIL,
                recipient=recipient,
                message=message,
                success=True
            )

        except Exception as e:
            logger.error(f"邮件发送失败: {e}")
            return NotificationRecord(
                record_id=record_id,
                event_id=event.event_id,
                notification_type=NotificationType.EMAIL,
                recipient=recipient,
                message=message,
                success=False,
                error_message=str(e)
            )

    def validate_config(self, config: Dict[str, Any]) -> bool:
        """验证邮件配置"""
        required_fields = ['smtp_host', 'sender']
        return all(field in config for field in required_fields)


class WebhookChannel(NotificationChannel):
    """
    Webhook通知渠道

    通过HTTP POST发送预警通知。
    """

    def __init__(
        self,
        default_url: str = "",
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 10.0
    ):
        """
        初始化Webhook渠道

        参数:
            default_url: 默认Webhook URL
            headers: HTTP请求头
            timeout: 超时时间
        """
        self.default_url = default_url
        self.headers = headers or {"Content-Type": "application/json"}
        self.timeout = timeout

    def send(
        self,
        event: WarningEvent,
        recipient: str,
        message: str
    ) -> NotificationRecord:
        """发送Webhook通知"""
        record_id = f"NR{datetime.now().strftime('%Y%m%d%H%M%S%f')}"

        # recipient作为URL，如果为空则使用默认URL
        url = recipient if recipient.startswith('http') else self.default_url

        if not url:
            return NotificationRecord(
                record_id=record_id,
                event_id=event.event_id,
                notification_type=NotificationType.WEBHOOK,
                recipient=recipient,
                message=message,
                success=False,
                error_message="未配置Webhook URL"
            )

        try:
            payload = {
                "event_id": event.event_id,
                "timestamp": event.timestamp.isoformat(),
                "level": event.level.value,
                "category": event.category.value,
                "source": event.source,
                "message": message,
                "current_value": event.current_value,
                "threshold": event.threshold,
            }

            data = json.dumps(payload, ensure_ascii=False).encode('utf-8')

            request = urllib.request.Request(
                url,
                data=data,
                headers=self.headers,
                method='POST'
            )

            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                response_code = response.getcode()

            if response_code == 200:
                logger.info(f"Webhook通知已发送: {url}")
                return NotificationRecord(
                    record_id=record_id,
                    event_id=event.event_id,
                    notification_type=NotificationType.WEBHOOK,
                    recipient=url,
                    message=message,
                    success=True
                )
            else:
                return NotificationRecord(
                    record_id=record_id,
                    event_id=event.event_id,
                    notification_type=NotificationType.WEBHOOK,
                    recipient=url,
                    message=message,
                    success=False,
                    error_message=f"HTTP {response_code}"
                )

        except urllib.error.URLError as e:
            logger.error(f"Webhook发送失败: {e}")
            return NotificationRecord(
                record_id=record_id,
                event_id=event.event_id,
                notification_type=NotificationType.WEBHOOK,
                recipient=url,
                message=message,
                success=False,
                error_message=str(e)
            )

    def validate_config(self, config: Dict[str, Any]) -> bool:
        """验证Webhook配置"""
        url = config.get('url', '')
        return url.startswith('http://') or url.startswith('https://')


class DatabaseChannel(NotificationChannel):
    """
    数据库记录渠道

    将预警通知记录到数据库（内存实现）。
    """

    def __init__(self):
        """初始化数据库渠道"""
        self._records: List[NotificationRecord] = []
        self._lock = threading.Lock()

    def send(
        self,
        event: WarningEvent,
        recipient: str,
        message: str
    ) -> NotificationRecord:
        """记录到数据库"""
        record_id = f"NR{datetime.now().strftime('%Y%m%d%H%M%S%f')}"

        record = NotificationRecord(
            record_id=record_id,
            event_id=event.event_id,
            notification_type=NotificationType.DATABASE,
            recipient=recipient,
            message=message,
            success=True
        )

        with self._lock:
            self._records.append(record)

        logger.debug(f"预警已记录到数据库: {event.event_id}")
        return record

    def validate_config(self, config: Dict[str, Any]) -> bool:
        """数据库渠道无需额外配置"""
        return True

    def get_records(
        self,
        event_id: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> List[NotificationRecord]:
        """
        获取记录

        参数:
            event_id: 事件编号筛选
            start_time: 开始时间
            end_time: 结束时间

        返回:
            通知记录列表
        """
        with self._lock:
            records = self._records.copy()

        if event_id:
            records = [r for r in records if r.event_id == event_id]

        if start_time:
            records = [r for r in records if r.sent_at >= start_time]

        if end_time:
            records = [r for r in records if r.sent_at <= end_time]

        return records


class CallbackChannel(NotificationChannel):
    """
    回调函数渠道

    通过用户提供的回调函数发送通知。
    """

    def __init__(self, callback: Optional[Callable[[WarningEvent, str], None]] = None):
        """
        初始化回调渠道

        参数:
            callback: 回调函数
        """
        self.callback = callback

    def send(
        self,
        event: WarningEvent,
        recipient: str,
        message: str
    ) -> NotificationRecord:
        """调用回调函数"""
        record_id = f"NR{datetime.now().strftime('%Y%m%d%H%M%S%f')}"

        try:
            if self.callback:
                self.callback(event, message)

            return NotificationRecord(
                record_id=record_id,
                event_id=event.event_id,
                notification_type=NotificationType.PUSH,
                recipient=recipient,
                message=message,
                success=True
            )

        except Exception as e:
            logger.error(f"回调执行失败: {e}")
            return NotificationRecord(
                record_id=record_id,
                event_id=event.event_id,
                notification_type=NotificationType.PUSH,
                recipient=recipient,
                message=message,
                success=False,
                error_message=str(e)
            )

    def validate_config(self, config: Dict[str, Any]) -> bool:
        """验证回调配置"""
        return True


class NotificationManager:
    """
    通知管理器

    管理多种通知渠道，处理预警通知的发送和记录。

    属性:
        channels: 通知渠道字典
        configs: 通知配置列表
        history: 通知历史

    方法:
        add_channel: 添加通知渠道
        add_config: 添加通知配置
        notify: 发送通知
        notify_async: 异步发送通知
    """

    def __init__(self):
        """初始化通知管理器"""
        self.channels: Dict[NotificationType, NotificationChannel] = {
            NotificationType.DATABASE: DatabaseChannel(),
        }
        self.configs: List[NotificationConfig] = []
        self._history: List[NotificationRecord] = []
        self._cooldowns: Dict[str, datetime] = {}
        self._notification_queue: queue.Queue = queue.Queue()
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        # 默认配置：数据库记录
        self.add_config(NotificationConfig(
            notification_type=NotificationType.DATABASE,
            enabled=True,
            min_level=RiskLevel.ATTENTION,
            recipients=["system"]
        ))

        logger.info("通知管理器已初始化")

    def add_channel(
        self,
        notification_type: NotificationType,
        channel: NotificationChannel
    ) -> None:
        """
        添加通知渠道

        参数:
            notification_type: 通知类型
            channel: 通知渠道
        """
        self.channels[notification_type] = channel
        logger.debug(f"通知渠道已添加: {notification_type.value}")

    def add_config(self, config: NotificationConfig) -> None:
        """
        添加通知配置

        参数:
            config: 通知配置
        """
        self.configs.append(config)

    def configure_email(
        self,
        smtp_host: str,
        smtp_port: int = 587,
        username: str = "",
        password: str = "",
        sender: str = "",
        recipients: List[str] = None,
        min_level: RiskLevel = RiskLevel.WARNING
    ) -> None:
        """
        配置邮件通知

        参数:
            smtp_host: SMTP服务器地址
            smtp_port: SMTP端口
            username: 用户名
            password: 密码
            sender: 发送者邮箱
            recipients: 接收者列表
            min_level: 最低触发等级
        """
        channel = EmailChannel(
            smtp_host=smtp_host,
            smtp_port=smtp_port,
            username=username,
            password=password,
            sender=sender
        )
        self.add_channel(NotificationType.EMAIL, channel)

        self.add_config(NotificationConfig(
            notification_type=NotificationType.EMAIL,
            enabled=True,
            min_level=min_level,
            recipients=recipients or []
        ))

    def configure_webhook(
        self,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        min_level: RiskLevel = RiskLevel.WARNING
    ) -> None:
        """
        配置Webhook通知

        参数:
            url: Webhook URL
            headers: HTTP请求头
            min_level: 最低触发等级
        """
        channel = WebhookChannel(default_url=url, headers=headers)
        self.add_channel(NotificationType.WEBHOOK, channel)

        self.add_config(NotificationConfig(
            notification_type=NotificationType.WEBHOOK,
            enabled=True,
            min_level=min_level,
            recipients=[url]
        ))

    def configure_callback(
        self,
        callback: Callable[[WarningEvent, str], None],
        min_level: RiskLevel = RiskLevel.WARNING
    ) -> None:
        """
        配置回调通知

        参数:
            callback: 回调函数
            min_level: 最低触发等级
        """
        channel = CallbackChannel(callback=callback)
        self.add_channel(NotificationType.PUSH, channel)

        self.add_config(NotificationConfig(
            notification_type=NotificationType.PUSH,
            enabled=True,
            min_level=min_level,
            recipients=["callback"]
        ))

    def start_async_worker(self) -> None:
        """启动异步通知工作线程"""
        if self._worker_thread and self._worker_thread.is_alive():
            return

        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._async_worker_loop,
            daemon=True
        )
        self._worker_thread.start()
        logger.info("异步通知工作线程已启动")

    def stop_async_worker(self) -> None:
        """停止异步通知工作线程"""
        self._stop_event.set()
        if self._worker_thread:
            self._worker_thread.join(timeout=5)
        logger.info("异步通知工作线程已停止")

    def _async_worker_loop(self) -> None:
        """异步通知工作循环"""
        while not self._stop_event.is_set():
            try:
                event, message = self._notification_queue.get(timeout=1)
                self._send_all(event, message)
            except queue.Empty:
                continue

    def notify(self, event: WarningEvent, message: Optional[str] = None) -> List[NotificationRecord]:
        """
        发送通知（同步）

        参数:
            event: 预警事件
            message: 自定义消息

        返回:
            通知记录列表
        """
        if message is None:
            message = self._format_message(event)

        return self._send_all(event, message)

    def notify_async(self, event: WarningEvent, message: Optional[str] = None) -> None:
        """
        发送通知（异步）

        参数:
            event: 预警事件
            message: 自定义消息
        """
        if message is None:
            message = self._format_message(event)

        self._notification_queue.put((event, message))

    def _send_all(self, event: WarningEvent, message: str) -> List[NotificationRecord]:
        """发送到所有配置的渠道"""
        records = []

        for config in self.configs:
            if not config.enabled:
                continue

            # 检查等级
            if self._level_priority(event.level) < self._level_priority(config.min_level):
                continue

            # 检查冷却
            cooldown_key = f"{config.notification_type.value}_{event.source}"
            if self._check_cooldown(cooldown_key, config.cooldown):
                continue

            # 获取渠道
            channel = self.channels.get(config.notification_type)
            if not channel:
                continue

            # 发送到所有接收者
            for recipient in config.recipients:
                record = channel.send(event, recipient, message)
                records.append(record)

                with self._lock:
                    self._history.append(record)

            # 更新冷却
            self._update_cooldown(cooldown_key)

        return records

    def _check_cooldown(self, key: str, cooldown: float) -> bool:
        """检查是否在冷却期"""
        last_time = self._cooldowns.get(key)
        if last_time is None:
            return False
        return (datetime.now() - last_time).total_seconds() < cooldown

    def _update_cooldown(self, key: str) -> None:
        """更新冷却时间"""
        self._cooldowns[key] = datetime.now()

    def _level_priority(self, level: RiskLevel) -> int:
        """等级优先级"""
        priorities = {
            RiskLevel.SAFE: 0,
            RiskLevel.ATTENTION: 1,
            RiskLevel.WARNING: 2,
            RiskLevel.ALARM: 3,
            RiskLevel.CRITICAL: 4,
        }
        return priorities.get(level, 0)

    def _format_message(self, event: WarningEvent) -> str:
        """格式化预警消息"""
        level_names = {
            RiskLevel.SAFE: "安全",
            RiskLevel.ATTENTION: "关注",
            RiskLevel.WARNING: "预警",
            RiskLevel.ALARM: "警报",
            RiskLevel.CRITICAL: "危急",
        }

        return (
            f"【{level_names.get(event.level, '')}】{event.message}\n"
            f"时间: {event.timestamp.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"来源: {event.source}\n"
            f"当前值: {event.current_value:.3f}\n"
            f"阈值: {event.threshold:.3f}"
        )

    def get_history(
        self,
        notification_type: Optional[NotificationType] = None,
        success_only: bool = False,
        limit: int = 100
    ) -> List[NotificationRecord]:
        """
        获取通知历史

        参数:
            notification_type: 通知类型筛选
            success_only: 仅返回成功的记录
            limit: 返回数量限制

        返回:
            通知记录列表
        """
        with self._lock:
            records = self._history.copy()

        if notification_type:
            records = [r for r in records if r.notification_type == notification_type]

        if success_only:
            records = [r for r in records if r.success]

        return records[-limit:]

    def clear_cooldowns(self) -> None:
        """清除所有冷却"""
        self._cooldowns.clear()
