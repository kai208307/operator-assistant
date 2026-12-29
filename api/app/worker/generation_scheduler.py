"""
该模块
    1 找到遗漏未发送的任务，发送celery队列里面
    2 找到重试任务，发送celery队列里面，判断重试时间
"""
import time
from datetime import datetime

from sqlalchemy import select

from app.db.session import SessionLocal
from app.models import GenerationJob, GenerationJobStatus
from app.services.generation_jobs import dispatch_generation_job


# 创建方法 到数据库表找到需要发送任务，调用进行方法
def run_need_send_task():
    # 查询数据库表得到需要发送任务列表 generation_jobs
    ## 查询条件
    ## 条件1：状态pending
    ## 条件2：next_run_at 发送时间 时间为空  当前时间大于等于发送时间
    now = datetime.now()
    with SessionLocal() as db:
        job_ids= list(db.scalars(
            select(GenerationJob.id).where(
                GenerationJob.status == GenerationJobStatus.PENDING,
                (GenerationJob.next_run_at.is_(None) | GenerationJob.next_run_at <= now),
            )
            .order_by(GenerationJob.started_at.asc(), GenerationJob.id.asc()) # 先进先出原则
            .limit(100) # 限制一次性查询多少条数据，避免一次性返回太多
        ))

        # 遍历查询到的所有任务id
        for job_id in job_ids:
            # 调用发送的方法后台任务
            dispatch_generation_job(job_id)

# 2 调用 轮询机制，每隔5s调用一次
def run():
    while True:
        run_need_send_task()
        time.sleep(5)

if __name__ == '__main__':
    run()