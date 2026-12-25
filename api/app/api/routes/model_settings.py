"""
该模块用于创建大模型路由
    该模块包含以下路由：
    1. 获取大模型设置，密钥以脱敏形式返回
    2. 用户自定义大模型配置，添加和修改
    请求每个接口前都需要做两件事情:
        1. 验证当前是否登录
        2. 验证当前用户是否有操作权限
"""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.routes.auth import require_edit_permission
from app.db.session import get_db
from app.models import User
from app.schemas import ModelSettingsRead, ModelSettingsUpdate
from app.services.model_settings import read_model_settings, update_model_settings

# 创建路由
router = APIRouter(prefix="/model-settings", tags=["model-settings"])
# 依赖注入对象准备
# 数据库session对象
SessionDep = Annotated[Session, Depends(get_db)]
# 校验是否登录和是否有操作权限
EdieDep = Annotated[User, Depends(require_edit_permission)]


# 读取大模型配置，密钥以脱敏形式返回
@router.get("", response_model=ModelSettingsRead)
def get_model_setting(db: SessionDep, _current_user: EdieDep) -> dict:
    return read_model_settings(db)


# 用户自定义大模型配置，添加和修改
@router.patch("", response_model=ModelSettingsRead)
def patch_model_settings(payload: ModelSettingsUpdate, db: SessionDep, _current_user: EdieDep):
    # update_model_settings 方法内payload需要的格式是dict，这里payload接收到的是对象，model_dump 对象转为dict
    return update_model_settings(payload.model_dump(exclude_unset=True), db)
