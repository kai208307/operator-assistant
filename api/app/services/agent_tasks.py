from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agents.harness import redact_snapshot
from app.agents.registry import WorkflowDefinition, get_workflow, is_workflow_enabled, route_intent
from app.core.config import get_settings
from app.models import (
    AgentApproval,
    AgentApprovalStatus,
    AgentConversation,
    AgentMemory,
    AgentMemoryStatus,
    AgentRiskLevel,
    AgentRun,
    AgentRunEvent,
    AgentRunStatus,
    AgentTask,
    AgentTaskStatus,
    OutboxEvent,
    Product,
    Store,
    User,
    UserRole,
    Workspace,
)
from app.schemas import AgentMemoryCreate, AgentTaskCreate


ACTIVE_RUN_STATUSES = {
    AgentRunStatus.QUEUED,
    AgentRunStatus.RUNNING,
    AgentRunStatus.AWAITING_REVIEW,
    AgentRunStatus.RESUME_QUEUED,
}


class AgentTaskConflictError(RuntimeError):
    pass


class AgentTaskStateError(RuntimeError):
    pass


class AgentApprovalExpiredError(AgentTaskStateError):
    pass


# 创建任务，运行与待投递消息
def create_agent_task(
    db: Session,
    *,
    workspace_id: int,
    requested_by: User,
    payload: AgentTaskCreate,
) -> tuple[AgentTask, AgentRun, OutboxEvent]:
    settings = get_settings()
    """
    分析步骤：
        1. 根据用户目标进行意图识别，根据关键词识别到选择哪个工作流
        2. 各种校验
            2.1 对敏感数据进行脱敏处理
            2.2 判断当前这些操作属于当前工作区 workspace
            2.3 限制工作区运行run最多不可超过10个，超过报错， 一个任务，多次执行
        3. 添加AgentTask：目标任务数据
        4. 添加AgentRun：一次运行数据
        5. 添加AgentRunEvents：一次运行日志数据
        6. 添加OutboxEvent：发件箱数据，后续发送消息到celery
    """
    # 1. 根据用户目标进行意图识别，根据关键词识别到选择哪个工作流
    workflow = _resolve_workflow(db=db, workspace_id=workspace_id, payload=payload)
    # 2.1 对敏感数据进行脱敏处理
    context_scope = redact_snapshot(payload.context_scope)
    # 2.2 判断当前这些操作属于当前工作区 workspace
    _validate_context_scope(
        db=db, workspace_id=workspace_id, workflow=workflow, context=context_scope
    )
    _enforce_workspace_concurrency(db=db, workspace_id=workspace_id)
    # 3. 添加AgentTask：目标任务数据
    task = AgentTask(
        workspace_id=workspace_id,
        requested_by_user_id=requested_by.id,
        workflow_key=workflow.key,
        workflow_version=workflow.version,
        title=payload.title or workflow.title,
        intent=payload.intent,
        status=AgentTaskStatus.QUEUED,
        risk_level=workflow.default_risk_level,
        context_scope=context_scope,
        input_payload=redact_snapshot(payload.input_payload),
        result_summary={},
        version_manifest=workflow.version_manifest,
    )
    db.add(task)
    db.flush()

    # 4. 添加AgentRun：一次运行数据
    product_id = _optional_int(context_scope.get("product_id"))

    run = AgentRun(
        thread_id=str(uuid4()),
        workspace_id=workspace_id,
        task_id=task.id,
        product_id=product_id,
        requested_by_user_id=requested_by.id,
        workflow_key=workflow.key,
        workflow_version=workflow.version,
        attempt=1,
        queue_name=settings.celery_agent_workflow_queue,
        status=AgentRunStatus.QUEUED,
        revision_count=0,
        max_revisions=1,
        budget={"max_total_tokens": 12000},
        usage={},
        version_manifest=workflow.version_manifest,
        context_snapshot={},
        draft_output={},
        quality_report={},
        final_output={},
        timeout_at=datetime.now() + timedelta(minutes=30),
    )
    db.add(run)
    db.flush()
    # 5. 添加AgentRunEvents：一次运行日志数据
    db.add(
        AgentRunEvent(
            run_id=run.id,
            event_type="queued",
            status=AgentRunStatus.QUEUED.value,
            message=f"{workflow.title}已进入受控工作流队列。",
            output_snapshot={"workflow": workflow.key, "version": workflow.version},
        )
    )
    # 6. 添加OutboxEvent：发件箱数据，后续发送消息到celery
    outbox_event = _enqueue_run_event(db, run=run, resume_payload=None, suffix="start")
    return task, run, outbox_event


# 取消任务
def cancel_agent_task(db: Session, *, task: AgentTask) -> None:
    """
    分析步骤：
        1. 判断task, 如果已完成/失败/已取消,不能再取消
        2. 查询task里面的所有run，把run状态变成取消，但是特殊情况：任务运行中不能取消
        3. 审批环节： 根据状态，做对应处理
    """
    # 1. 判断task, 如果已完成/失败/已取消,不能再取消
    if task.status in {AgentTaskStatus.COMPLETED, AgentTaskStatus.FAILED, AgentTaskStatus.CANCELLED}:
        raise AgentTaskConflictError("Task is already completed, failed, or cancelled, 不能再取消了！")
    now = datetime.now()
    task.status = AgentTaskStatus.CANCELLED
    task.cancelled_at = now
    task.finished_at = now
    # 2. 查询task里面的所有run，把run状态变成取消，但是特殊情况：任务运行中不能取消
    runs = db.scalars(select(AgentRun).where(AgentRun.task_id == task.id)).all()
    # 遍历查询到的所有run
    for run in runs:
        if run.status in ACTIVE_RUN_STATUSES:
            if run.status != AgentRunStatus.RUNNING:
                run.status = AgentTaskStatus.CANCELLED
                run.finished_at = now
        # 记录日志
        db.add(AgentRunEvent(
            run_id=run.id,
            event_type="cancel_requested",
            status=run.status.value,
            message="用户请求取消Agent Task!"
        ))

    # 查询当前task下面等待审批 pending,状态改为cancel
    approvals = db.scalars(
        select(AgentApproval).where(AgentApproval.task_id == task.id, AgentApproval.status == AgentApprovalStatus.PENDING)
    ).all()

    for approval in approvals:
        approval.status = AgentApprovalStatus.CANCELLED
        approval.decided_at = now
        approval.note="任务已取消，待处理审批同步关闭！"


# 处理决策Agent审批
def decide_agent_approval(
    db: Session,
    *,
    approval: AgentApproval,
    reviewer: User,
    reviewer_role: UserRole,
    decision: str,
    note: str | None,
    decision_payload: dict[str, Any],
) -> OutboxEvent | None:
    """处理决策Agent审批；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
    # 1. 审批状态必须是待处理
    if approval.status != AgentApprovalStatus.PENDING:
        raise  AgentTaskStateError("当前任务状态不是待处理状态，不能进行审批操作!")
    # 2. 风险等级必须是R3，并且审批人的操作权限必须是owner
    if approval.risk_level == AgentRiskLevel.R3 and reviewer_role != UserRole.OWNER:
        raise AgentTaskStateError("当前审批人权限不是owner，不能进行审批操作!")

    # 3. 任务或运行不存在
    run = db.get(AgentRun, approval.run_id)
    task = db.get(AgentTask, approval.task_id)
    if task is None or run is None:
        raise AgentTaskStateError("任务或运行不存在")

    # 或不属于当前工作区，或运行与任务不匹配
    if (task.workspace_id != approval.workspace_id or run.workspace_id != approval.workspace_id or run.task_id != task.id):
        raise AgentTaskStateError("Approval target is outside current Workspace")

    # 4. 有效期早于当前时间, 状态变更为过期
    now = datetime.now()
    if approval.expires_at is not None and _is_due(approval.expires_at, now):
        approval.status = AgentApprovalStatus.EXPIRED
        approval.decided_at = now
        approval.note = "审批已超过有效期，未执行受控操作"

        task.status = AgentTaskStatus.CANCELLED
        task.finished_at  =now

        run.status = AgentRunStatus.CANCELLED
        run.finished_at = now
        run.lease_owner = None
        run.lease_expires_at = None
        raise AgentApprovalExpiredError("Approval has expired")
    # 5. 根据审批结果做不同的处理
    approval.status = AgentApprovalStatus.APPROVED if decision == "approve" else AgentApprovalStatus.REJECTED
    approval.decided_by_user_id = reviewer.id
    approval.decision_payload = redact_snapshot(decision_payload)
    approval.note = note
    approval.decided_at = now
    # 审批驳回
    if decision == "reject":
        task.status = AgentTaskStatus.CANCELLED
        task.finished_at = now

        run.status = AgentRunStatus.CANCELLED
        run.finished_at = now
        run.final_output = {"decision": "reject", "note": note}

        db.add(
            AgentRunEvent(
                run_id=run.id,
                event_type="approval_rejected",
                status=AgentRunStatus.REJECTED.value,
                message=note or "审批已拒绝。",
            )
        )
        return None
    # 审批通过
    task.status = AgentTaskStatus.QUEUED
    run.status = AgentRunStatus.RESUME_QUEUED
    db.add(
        AgentRunEvent(
            run_id=run.id,
            event_type="approval_accepted",
            status=AgentRunStatus.RESUME_QUEUED.value,
            message="审批已通过，等待恢复工作流。",
        )
    )
    resume_payload = {"decision": "approve", **redact_snapshot(decision_payload)}
    return _enqueue_run_event(
        db, run=run, resume_payload=resume_payload, suffix=f"approval-{approval.id}"
    )

# 创建Agent记忆
def create_agent_memory(
    db: Session,
    *,
    workspace_id: int,
    created_by: User,
    payload: AgentMemoryCreate,
) -> AgentMemory:
    """创建Agent记忆；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
    effective_at = payload.effective_at or datetime.now(UTC)
    if payload.expires_at is not None and _is_due(payload.expires_at, effective_at):
        raise AgentTaskStateError("Memory expires_at must be later than effective_at")
    _validate_memory_scope(
        db,
        workspace_id=workspace_id,
        scope_type=payload.scope_type,
        scope_id=payload.scope_id,
        user_id=created_by.id,
    )
    _validate_memory_source(
        db,
        workspace_id=workspace_id,
        source_type=payload.source_type,
        source_reference=payload.source_reference,
    )
    memory = AgentMemory(
        workspace_id=workspace_id,
        created_by_user_id=created_by.id,
        scope_type=payload.scope_type,
        scope_id=payload.scope_id,
        memory_key=payload.memory_key,
        schema_version=payload.schema_version,
        content=redact_snapshot(payload.content),
        source_type=payload.source_type,
        source_reference=redact_snapshot(payload.source_reference),
        status=AgentMemoryStatus.ACTIVE,
        effective_at=effective_at,
        expires_at=payload.expires_at,
    )
    db.add(memory)
    db.flush()
    return memory


def revoke_agent_memory(memory: AgentMemory) -> None:
    """撤销Agent记忆；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    if memory.status != AgentMemoryStatus.ACTIVE:
        raise AgentTaskStateError("Agent memory is not active")
    memory.status = AgentMemoryStatus.REVOKED
    memory.revoked_at = datetime.now(UTC)


def _resolve_workflow(
    db: Session,
    *,
    workspace_id: int,
    payload: AgentTaskCreate,
) -> WorkflowDefinition:
    """解析工作流；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
    if payload.workflow_key:
        try:
            workflow = get_workflow(payload.workflow_key)
        except KeyError as exc:
            raise AgentTaskStateError(str(exc)) from exc
    else:
        workflow = route_intent(payload.intent or "")
    workspace = db.get(Workspace, workspace_id)
    if workspace is None or not is_workflow_enabled(workspace.settings, workflow.key):
        raise AgentTaskStateError(f"Workflow is disabled for current Workspace: {workflow.key}")
    return workflow


def _validate_context_scope(
    db: Session,
    *,
    workspace_id: int,
    workflow: WorkflowDefinition,
    context: dict[str, Any],
) -> None:
    """校验上下文作用域；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
    if not any(context.get(key) is not None for key in workflow.required_context_any):
        joined = ", ".join(workflow.required_context_any)
        raise AgentTaskStateError(f"Workflow requires one context field: {joined}")
    product = None
    product_id = _optional_int(context.get("product_id"))
    if product_id is not None:
        product = db.get(Product, product_id)
        if product is None or product.workspace_id != workspace_id:
            raise AgentTaskStateError("Product does not belong to current Workspace")
    store = None
    store_id = _optional_int(context.get("store_id"))
    if store_id is not None:
        store = db.get(Store, store_id)
        if store is None or store.workspace_id != workspace_id:
            raise AgentTaskStateError("Store does not belong to current Workspace")
    if product is not None and store is not None and product.store_id != store.id:
        raise AgentTaskStateError("Product does not belong to selected Store")


def _validate_conversation(db: Session, *, workspace_id: int, conversation_id: int | None) -> None:
    """校验会话；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
    if conversation_id is None:
        return
    conversation = db.get(AgentConversation, conversation_id)
    if conversation is None or conversation.workspace_id != workspace_id:
        raise AgentTaskStateError("Conversation does not belong to current Workspace")


def _validate_memory_scope(
    db: Session,
    *,
    workspace_id: int,
    scope_type: str,
    scope_id: str | None,
    user_id: int | None = None,
) -> None:
    """校验记忆作用域；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
    if scope_type == "workspace":
        if scope_id not in {None, str(workspace_id)}:
            raise AgentTaskStateError("Workspace memory scope does not match current Workspace")
        return
    if scope_id is None:
        raise AgentTaskStateError(f"{scope_type} memory requires scope_id")
    if scope_type == "product":
        product = db.get(Product, int(scope_id))
        if product is None or product.workspace_id != workspace_id:
            raise AgentTaskStateError("Product memory scope is outside current Workspace")
    elif scope_type == "store":
        store = db.get(Store, int(scope_id))
        if store is None or store.workspace_id != workspace_id:
            raise AgentTaskStateError("Store memory scope is outside current Workspace")
    elif scope_type == "user":
        if user_id is None or scope_id != str(user_id):
            raise AgentTaskStateError("User memory can only target the current user")


def _validate_memory_source(
    db: Session,
    *,
    workspace_id: int,
    source_type: str,
    source_reference: dict[str, Any],
) -> None:
    """校验记忆source；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
    if source_type != "approved_task":
        return
    task_id = _optional_int(source_reference.get("task_id"))
    if task_id is None:
        raise AgentTaskStateError("approved_task memory requires source_reference.task_id")
    task = db.get(AgentTask, task_id)
    if (
        task is None
        or task.workspace_id != workspace_id
        or task.status != AgentTaskStatus.COMPLETED
    ):
        raise AgentTaskStateError("Memory source task is not an approved completed task")


def _enforce_workspace_concurrency(db: Session, *, workspace_id: int) -> None:
    # 锁定 Workspace 行，把“计数 + 新建 Run”串行化，防止并发请求穿透十任务上限。
    """强制检查Workspaceconcurrency；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
    workspace = db.scalar(select(Workspace).where(Workspace.id == workspace_id).with_for_update())
    if workspace is None:
        raise AgentTaskStateError("Workspace does not exist")
    active_count = db.scalar(
        select(func.count(AgentRun.id)).where(
            AgentRun.workspace_id == workspace_id,
            AgentRun.status.in_(ACTIVE_RUN_STATUSES),
        )
    )
    if int(active_count or 0) >= 10:
        raise AgentTaskConflictError("Workspace has reached the 10-run concurrency limit")


def _enqueue_run_event(
    db: Session,
    *,
    run: AgentRun,
    resume_payload: dict[str, Any] | None,
    suffix: str,
) -> OutboxEvent:
    """enqueue执行事件；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
    event = OutboxEvent(
        workspace_id=run.workspace_id,
        aggregate_type="agent_run",
        aggregate_id=str(run.id),
        event_type="workflow.run.requested",
        payload={"run_id": run.id, "resume_payload": resume_payload},
        idempotency_key=f"agent-run:{run.id}:{suffix}",
        status="pending",
        attempts=0,
        available_at=datetime.now(UTC),
    )
    db.add(event)
    db.flush()
    return event


def _optional_int(value: Any) -> int | None:
    """可选int；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise AgentTaskStateError("Context identifiers must be integers") from exc


def _is_due(value: datetime, now: datetime) -> bool:
    """判断到期；只交换结构化 Agent 状态或受控工具结果，支持 checkpoint、审计与恢复。"""
    if value.tzinfo is None:
        return value <= now.replace(tzinfo=None)
    return value <= now
