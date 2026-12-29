"""
该模块用于创建可以发送到celery队列里面的任务方法
"""

from app.services.generation_jobs import run_generation_job
from app.worker.celery_app import celery_app


@celery_app.task(name="generation.run_generation_job")
def run_generation_job_task(job_id: int, worker_id="celery-worker") -> None:
    run_generation_job(job_id=job_id, worker_id=worker_id)
