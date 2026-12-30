from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from threading import Event, Thread
from uuid import uuid4

from celery.concurrency import thread
from sqlalchemy import or_, select, update
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.models import AgentRun, AgentRunStatus


LEASE_DURATION = timedelta(minutes=5)
HEARTBEAT_INTERVAL_SECONDS = 60


class AgentLeaseLostError(RuntimeError):
    pass


def create_lease_owner(prefix: str, run_id: int) -> str:
    """创建租约owner；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    return f"{prefix}:{run_id}:{uuid4()}"


# 所有要修改 AgentRun 业务状态前，必须调用本函数做前置校验，
# 校验并获取有效租约
def require_active_lease(
    db: Session,
    *,
    run_id: int,
    lease_owner: str | None,
    for_update: bool = False,
) -> AgentRun:
    # run 数据库记录不存在
    statement = select(AgentRun).where(AgentRun.id == run_id)
    if for_update:  # populate_existing=True覆盖旧值
        statement = statement.with_for_update().execution_options(populate_existing=True)
    run = db.scalar(statement)
    now = datetime.now()
    if run is None:
        raise AgentLeaseLostError("Agent run does not exist")
    # run 状态不是 `RUNNING` → 已经终止 / 暂停，无权操作
    if run.status != AgentRunStatus.RUNNING:
        raise AgentLeaseLostError(f"Agent run is no longer running: {run.status.value}")

    #  数据库里 `lease_owner` 和当前传入的不一致 → **
    #  已经被别的 worker 抢占租约，本实例作废**
    if lease_owner is not None and run.lease_owner != lease_owner:
        raise AgentLeaseLostError("Agent run lease has been replaced")
    # 用户已经请求取消任务，停止执行
    if run.cancel_requested_at is not None:
        raise AgentLeaseLostError("Agent run cancellation was requested")

    # run 整体超时，停止执行
    if run.timeout_at is not None and _is_due(run.timeout_at, now):
        raise AgentLeaseLostError("Agent run exceeded timeout")
    return run


# 续租方法，把租约到期时间往后推 5分钟
def renew_active_lease(db: Session, *, run: AgentRun) -> None:
    run.lease_expires_at = datetime.now() + LEASE_DURATION


@contextmanager
def agent_lease_heartbeat(run_id: int, lease_owner: str) -> Generator[None, None, None]:
    # 线程同步工具
    stopped = Event()

    def heartbeat() -> None:
        # while True:
        # 没有set  stopped.wait(60)返回false
        #    set  stopped.wait(60)返回true
        while not stopped.wait(60):
            now = datetime.now()
            try:
                with SessionLocal() as db:
                    result = db.execute(
                        update(AgentRun)
                        .where(
                            AgentRun.id == run_id,
                            AgentRun.status == AgentRunStatus.RUNNING,
                            AgentRun.lease_owner == lease_owner,
                            # 没有取消
                            AgentRun.cancel_requested_at.is_(None),
                            # 没有超时时间，或者超时
                            or_(AgentRun.timeout_at.is_(None), AgentRun.timeout_at > now),
                        )
                        .values(lease_expires_at=now + LEASE_DURATION)
                    )
                    db.commit()
                    if result.rowcount != 1:  # 不是1，当前没有正在运行任务
                        return
            except Exception:
                continue

    # 创建守护线程
    thread = Thread(target=heartbeat, name="heart-beat-{run_id}", daemon=True)
    thread.start()

    # 主体流程
    try:
        yield
    finally:
        # 唤醒
        stopped.set()
        # 关闭
        thread.join(timeout=1)


# 使用守护线程方式实现租约续租操作
# 线程同步工具
# stopped = Event()
#
# def heartbeat()->None:
#     while not stopped.wait(60):
#         with SessionLocal() as db:
#
#
# # 创建守护线程
# # thread = Thread(daemon=True)
# # thread.start()
#
# # 阻塞
# # stopped.wait(5)
# #
# # # 唤醒阻塞线程
# # stopped.set()
# #
# # thread.join(timeout=5)


# todo 检测心跳续租


def _is_due(value: datetime, now: datetime) -> bool:
    """判断到期；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    if value.tzinfo is None:
        return value <= now.replace(tzinfo=None)
    return value <= now
