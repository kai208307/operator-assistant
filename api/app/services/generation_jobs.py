from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.models import (
    GenerationJob,
    GenerationJobStatus,
    CreativePlan,
    GenerationJobKind,
    GenerationJobEvent,
)
from app.services.generated_assets import create_generated_asset
from app.services.image_generation import generate_main_image_asset
from app.services.video_generation import generate_video_asset


# 执行方法
## 1. 从数据库表获取要执行任务
## 2. 调用具体业务方法(图片或视频)
## 3. 生成图片方法返回数据保存最终生成素材之后的表里面


# 把状态改为running
def _update_job_running(job: GenerationJob, worker_id: str):
    job.status = GenerationJobStatus.RUNNING
    job.attempts += 1
    job.started_at = datetime.now()
    job.finished_at = None
    job.locked_at = job.started_at
    job.locked_by = worker_id
    record_generation_job_event(
        job,
        "started",
        message="worker 已开始执行生成任务。",
        payload={"attempts": job.attempts},
        worker_id=worker_id,
    )


def _mark_fail_or_retry(job: GenerationJob, e: Exception) -> None:
    error = str(e)[:100]
    if job.attempts < job.max_attempts:
        job.status = GenerationJobStatus.PENDING
        # 算法： 根据重试次数决定重试时间
        #     minutes   1 * 2 = 2
        #               2 * 2 = 4
        #               3 * 2 = 6
        job.next_run_at = datetime.now() + timedelta(minutes=max(job.max_attempts * 2, 1))
        # 记录日志
        record_generation_job_event(
            job,
            "retry_scheduled",
            message=error,
            payload={"attempts": job.attempts, "next_run_at": job.next_run_at.isoformat()},
        )
        return
    # 重试多次执行失败，记录错误信息
    job.status = GenerationJobStatus.FAILED
    job.next_run_at = None
    record_generation_job_event(
        job,
        "failed",
        message=error,
        payload={"attempts": job.attempts},
    )


def _call_generated_asset(db: Session, creative_plan: CreativePlan, job: GenerationJob) -> dict:
    # 判断当前是图片还是视频
    if job.kind == GenerationJobKind.MAIN_IMAGE_ASSET:
        # 调用生成图片文件方法
        asset = generate_main_image_asset(creative_plan)
        # 把生成图片返回数据，添加业务表里面 generated_assets，为了后面流程使用
        _append_generated_asset(creative_plan, "generated_images", asset)
        create_generated_asset(
            db=db,
            creative_plan=creative_plan,
            asset_type="image",
            asset=asset,
            generation_job_id=job.id,
        )
        return asset

    if job.kind == GenerationJobKind.VIDEO_ASSET:
        asset = generate_video_asset(creative_plan)
        _append_generated_asset(creative_plan, "generated_videos", asset)
        create_generated_asset(
            db=db,
            creative_plan=creative_plan,
            asset_type="video",
            asset=asset,
            generation_job_id=job.id,
        )
        return asset
    raise RuntimeError(f"Generation job with kind {job.kind} not found")


# 添加任务数据
def enqueue_generation_job(
    db: Session,
    product_id: int,
    creative_plan_id: int,
    kind: GenerationJobKind,
    max_attempts: int = 3,
) -> GenerationJob:
    # 生成图片/视频可能耗时较长，API 只负责落任务记录，实际执行交给后台队列并保留可追踪状态。
    """enqueue生成任务任务；集中执行业务校验、状态变更与持久化，并返回可验证结果。"""
    # 按“输入归一化 → 业务校验 → 状态或持久化”推进，异常不得留下半完成结果。
    job = GenerationJob(
        product_id=product_id,
        creative_plan_id=creative_plan_id,
        kind=kind,
        status=GenerationJobStatus.PENDING,
        result={},
        attempts=0,
        max_attempts=max_attempts,
        next_run_at=datetime.now(),
    )
    db.add(job)
    record_generation_job_event(
        job,
        "queued",
        message="生成任务已入队。",
        payload={"kind": kind.value, "max_attempts": max_attempts},
    )
    return job


# 添加generation_job_events表操作任务日志信息
def record_generation_job_event(
    job: GenerationJob,
    event_type: str,
    *,
    message: str | None = None,
    payload: dict | None = None,
    worker_id: str | None = None,
) -> GenerationJobEvent:
    # 事件日志用于排查任务生命周期，只记录状态和安全摘要，不保存模型 API key 或完整外部响应。
    """记录生成任务任务事件；集中执行业务校验、状态变更与持久化，并返回可验证结果。"""
    # 按“输入归一化 → 业务校验 → 状态或持久化”推进，异常不得留下半完成结果。
    event = GenerationJobEvent(
        event_type=event_type,
        status=job.status,
        message=message,
        payload=payload or {},
        worker_id=worker_id,
    )
    job.events.append(event)
    return event


def run_generation_job(job_id: int, worker_id: str = "fastapi-background") -> None:
    ## 1 从数据库表获取要执行任务
    """
    * 并发问题：加锁，
    * 把操作那一行数据添加行锁
    * 因为目前代码有多个地方读取表里面任务进行发送
    * 判断：相同任务只发送一次到队列里面
    """
    # with_for_update=True 行锁
    with SessionLocal() as db:
        job = db.get(GenerationJob, job_id, with_for_update=True)
        # 判断job是否为空，状态是否是pending
        if job is None or job.status != GenerationJobStatus.PENDING:
            return
        # 把状态改为running
        _update_job_running(job, worker_id)
        # job状态修改为running，释放锁
        db.commit()

        try:
            # 调用具体业务方法
            # 获取创意方案
            creative_plan = db.scalars(
                select(CreativePlan).where(CreativePlan.id == job.creative_plan_id)
            ).first()
            if creative_plan is None:
                raise RuntimeError(f"Creative plan with id {job.creative_plan_id} not found")

            # 调用生成图片或者视频文件方法
            result = _call_generated_asset(db, creative_plan, job)

            # 修改任务状态
            job.result = result
            job.status = GenerationJobStatus.SUCCEEDED
            job.error = None
            job.next_run_at = None
            record_generation_job_event(
                job,
                "succeeded",
                message="生成任务执行成功。",
                payload={"result_url": result.get("url"), "attempts": job.attempts},
                worker_id=worker_id,
            )

        except Exception as e:
            # 处理执行任务失败信息记录
            _mark_fail_or_retry(job, e)
        finally:
            job.locked_at = None
            job.locked_by = None
            job.finished_at = datetime.now()
            db.commit()


def dispatch_generation_job(job_id: int, background_task: object | None = None) -> None:
    settings = get_settings()
    # 参数inline: 后台任务使用background_task创建
    if settings.task_queue_backend == "inline":
        if background_task is not None and hasattr(background_task, "add_task"):
            background_task.add_task(run_generation_job, job_id)
            return

    #     celery：使用celery+redis创建后台任务
    if settings.task_queue_backend == "celery":
        from app.worker.tasks import run_generation_job_task

        # 任务发送celery队列里面 dealy方法
        run_generation_job_task.delay(job_id)
        return
    run_generation_job(job_id)


# ------------------------------------------------------------
# 追加生成素材方法
def _append_generated_asset(creative_plan: CreativePlan, key: str, asset: dict) -> None:
    """追加生成素材，统一主流程中的格式、默认值和异常边界。"""
    content = dict(creative_plan.content or {})
    existing = content.get(key, [])
    if not isinstance(existing, list):
        existing = []
    # 最新素材放在最前面，详情页展示和运营复核时优先看到最近一次生成结果。
    content[key] = [asset, *existing]
    creative_plan.content = content


# 重试 ： 生成任务任务记录
def retry_generation_job_record(job: GenerationJob) -> None:
    job.status = GenerationJobStatus.PENDING
    job.result = {}
    job.error = None
    job.locked_at = None
    job.locked_by = None
    job.started_at = None
    job.finished_at = None
    job.next_run_at = datetime.now()
    record_generation_job_event(
        job,
        "retry_requested",
        message="用户请求重试生成任务。",
        payload={"next_run_at": job.next_run_at},
    )


# 取消 ： 生成任务任务记录
def cancel_generation_job_record(job: GenerationJob, *, reason: str | None = None) -> bool:
    if job.status not in {GenerationJobStatus.PENDING, GenerationJobStatus.RUNNING}:
        return False
    job.status = GenerationJobStatus.CANCELLED
    job.error = reason or "任务已取消。"
    job.locked_at = None
    job.locked_by = None
    job.next_run_at = None
    job.finished_at = datetime.now()
    record_generation_job_event(
        job,
        "cancelled",
        message=job.error,
        payload={"reason": reason or "user_cancelled"},
    )
    return True


def mark_stale_running_generation_jobs(
    db: Session,
    *,
    timeout_minutes: int = 10,
    now: datetime | None = None,
) -> int:
    """标记超时running生成任务jobs；集中执行业务校验、状态变更与持久化，并返回可验证结果。"""
    # 按“输入归一化 → 业务校验 → 状态或持久化”推进，异常不得留下半完成结果。
    current_time = now or datetime.now()
    deadline = current_time - timedelta(minutes=timeout_minutes)
    jobs = db.scalars(
        select(GenerationJob).where(
            GenerationJob.status == GenerationJobStatus.RUNNING,
            GenerationJob.started_at.is_not(None),
            GenerationJob.started_at <= deadline,
        )
    ).all()
    for job in jobs:
        # 超时任务视为 worker 执行链路中断：释放锁并按重试策略重新排队，避免长期卡在 running。
        _mark_fail_or_retry(
            job, RuntimeError(f"生成任务运行超过 {timeout_minutes} 分钟，已按超时处理。")
        )
        job.locked_at = None
        job.locked_by = None
        job.finished_at = current_time
        record_generation_job_event(
            job,
            "timeout_checked",
            message="调度器已处理运行超时任务。",
            payload={"timeout_minutes": timeout_minutes},
        )
    db.commit()
    return len(jobs)


def process_next_generation_job(worker_id: str = "fastapi-background") -> int | None:
    """处理下次生成任务任务；集中执行业务校验、状态变更与持久化，并返回可验证结果。"""
    # 按“输入归一化 → 业务校验 → 状态或持久化”推进，异常不得留下半完成结果。
    now = datetime.now()
    with SessionLocal() as db:
        # 单次只取最早可执行任务，便于用定时器或单 worker 轮询时控制并发和重试节奏。
        statement = (
            select(GenerationJob)
            .where(
                GenerationJob.status == GenerationJobStatus.PENDING,
                (GenerationJob.next_run_at.is_(None)) | (GenerationJob.next_run_at <= now),
            )
            .order_by(GenerationJob.created_at.asc())
            .limit(1)
        )
        job = db.scalars(statement).first()
        if job is None:
            return None
        job_id = job.id

    run_generation_job(job_id, worker_id=worker_id)
    return job_id
