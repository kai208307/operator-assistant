"""
该模块是用来
    读取数据库获取大模型配置
    读取配置文件获取大模型配置
        首先读取数据库，因为数据库内存储的是用户设置的信息，优先读取，如果读取到数据，则直接使用
            如果数据库未读取到数据，则读取配置文件内的数据并使用
"""

from operator import iadd
from select import select
from types import SimpleNamespace
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import SessionLocal
from app.models import ModelTarget, ModelProviderSetting

TARGETS = {"text": ModelTarget.TEXT, "image": ModelTarget.IMAGE, "video": ModelTarget.VIDEO}


def _rows_from_session(db: Session | None = None) -> dict[ModelTarget, ModelProviderSetting]:
    """
    读取数据库配置
    :param db:
    :return:
    """
    # sql语句读取数据库model_provider_settings表的所有数据
    rows: list[ModelProviderSetting] = db.scalars(ModelProviderSetting).all()
    return {row.target: row for row in rows}


def _read_rows(db: Session | None = None) -> dict[ModelTarget, ModelProviderSetting]:
    """
    读取数据库获取大模型配置
    :param db: 数据库
    :return: 大模型配置
    """
    if not db:  # 不为空
        # 读取数据库配置，sql语句查询
        return _rows_from_session(db)

    # 数据库为空，创建数据库
    try:
        with SessionLocal() as session:
            return _rows_from_session(session)
    except Exception:
        return {}


"""
    SimpleNamespace 是一个用于创建命名空间对象的类，它允许你创建一个对象，并给这个对象的属性赋值。随便加属性 dict[Any,Any]
"""


def _row_value(row: ModelProviderSetting, field: str, env_value: Any) -> Any:
    """
    文本语言大模型数据库和配置文件合并后的数据
    :param row: 数据库大模型配置
    :param field: 大模型字段
    :param env_value: 配置文件的值
    :return:
    """
    if not row:  # 数据库内大模型配置为空，直接返回配置文件内的数据
        return env_value
    # 数据库内数据不为空
    value = getattr(row, field)
    # 数据库内属性值为空，返回配置文件的值
    if value is None or value == "":
        return env_value
    # 不为空，返回数据库内属性值
    return value


def _effective_text(
    settings: Settings, text: ModelProviderSetting | None = None
) -> SimpleNamespace:
    """
    获取配置文件文本语言大模型配置
    :param settings: 配置文件
    :param param:
    :return: 文本语言大模型配置
    """
    return SimpleNamespace(
        llm_base_url=_row_value(text, "base_url", settings.llm_base_url),
        llm_api_key=_row_value(text, "api_key", settings.llm_api_key),
        llm_model=_row_value(text, "model", settings.llm_model),
    )


def _effective_image(
    settings: Settings, image: ModelProviderSetting | None = None
) -> SimpleNamespace:
    """
    获取配置文件图片大模型配置
    :param settings:
    :param param:
    :return: 图片大模型配置
    """
    """生效图片，统一主流程中的格式、默认值和异常边界。"""
    # 按“输入归一化 → 业务校验 → 状态或持久化”推进，异常不得留下半完成结果。
    return SimpleNamespace(
        image_provider=_row_value(image, "provider", settings.image_provider),
        image_base_url=_row_value(image, "base_url", settings.image_base_url),
        image_api_key=_row_value(image, "api_key", settings.image_api_key),
        image_model=_row_value(image, "model", settings.image_model),
        image_size=_row_value(image, "size", settings.image_size) or "1024*1024",
        image_workspace_id=_row_value(image, "workspace_id", settings.image_workspace_id),
        image_poll_interval_seconds=_row_value(
            image,
            "poll_interval_seconds",
            settings.image_poll_interval_seconds,
        )
        or 5,
        image_poll_max_attempts=_row_value(
            image,
            "poll_max_attempts",
            settings.image_poll_max_attempts,
        )
        or 24,
    )


def _effective_video(
    settings: Settings | None = None, video: ModelProviderSetting | None = None
) -> SimpleNamespace:
    """
    获取配置文件视频大模型配置
    :param settings:
    :param param:
    :return: 视频大模型配置
    """
    """生效视频，统一主流程中的格式、默认值和异常边界。"""
    # 按“输入归一化 → 业务校验 → 状态或持久化”推进，异常不得留下半完成结果。
    return SimpleNamespace(
        video_provider=_row_value(video, "provider", settings.video_provider),
        video_base_url=_row_value(video, "base_url", settings.video_base_url),
        video_api_key=_row_value(video, "api_key", settings.video_api_key),
        video_model=_row_value(video, "model", settings.video_model),
        video_size=_row_value(video, "size", settings.video_size) or "1280*720",
        video_duration=_row_value(video, "duration", settings.video_duration) or 2,
        video_workspace_id=_row_value(video, "workspace_id", settings.video_workspace_id),
        video_poll_interval_seconds=_row_value(
            video,
            "poll_interval_seconds",
            settings.video_poll_interval_seconds,
        )
        or 10,
        video_poll_max_attempts=_row_value(
            video,
            "poll_max_attempts",
            settings.video_poll_max_attempts,
        )
        or 36,
    )


def _mask_secret(llm_api_key: str | None) -> str:
    """
    脱敏规则:(规则按实际给定的需求改变)
        length小于等于6，都显示*
        length大于6小于等于16，前3个后3个显示，中间*
        length大于16，前7个后6个显示，中间*
    :param llm_api_key: 脱敏，*显示
    :return:
    """
    if not llm_api_key:
        return ""

    if len(llm_api_key) <= 6:
        return "*" * len(llm_api_key)
    elif len(llm_api_key) <= 16:
        return llm_api_key[:3] + "*" * (len(llm_api_key) - 6) + llm_api_key[-3:]
    else:
        return llm_api_key[:7] + "*" * (len(llm_api_key) - 13) + llm_api_key[-6:]


# 1. 返回大模型配置数据，显示使用，api-key脱敏
def read_model_settings(db: Session | None = None, settings: Settings | None = None) -> dict:
    """
    思考:
        1. 读取数据库配置(用户设置) db
        2. 读取配置文件配置(默认设置) settings
    :return:
    """
    # 严谨一点，判断下配置文件内是否有数据，没有的话，调用get_settings()
    settings = settings or get_settings()
    # 读取数据库大模型配置
    rows: dict = _read_rows(db)
    ## 获取数据库大模型配置，判断是否存在，如果不存在，则读取配置文件
    # 合并文本大模型配置
    text = _effective_text(settings, rows.get(ModelTarget.TEXT))
    image = _effective_image(settings, rows.get(ModelTarget.IMAGE))
    video = _effective_video(settings, rows.get(ModelTarget.VIDEO))

    return {
        "text": {
            "base_url": text.llm_base_url or "",
            # 返回脱敏 key
            "api_key_masked": _mask_secret(text.llm_api_key),
            "has_api_key": bool(text.llm_api_key),
            "model": text.llm_model or "",
        },
        "image": {
            "provider": image.image_provider or "",
            "base_url": image.image_base_url or "",
            "api_key_masked": _mask_secret(image.image_api_key),
            "has_api_key": bool(image.image_api_key),
            "model": image.image_model or "",
            "size": image.image_size,
            "workspace_id": image.image_workspace_id or "",
            "poll_interval_seconds": image.image_poll_interval_seconds,
            "poll_max_attempts": image.image_poll_max_attempts,
        },
        "video": {
            "provider": video.video_provider or "",
            "base_url": video.video_base_url or "",
            "api_key_masked": _mask_secret(video.video_api_key),
            "has_api_key": bool(video.video_api_key),
            "model": video.video_model or "",
            "size": video.video_size,
            "duration": video.video_duration,
            "workspace_id": video.video_workspace_id or "",
            "poll_interval_seconds": video.video_poll_interval_seconds,
            "poll_max_attempts": video.video_poll_max_attempts,
        },
    }


def _set_if_present(
    row: ModelProviderSetting, field: str, payload: dict, payload_field: str
) -> None:
    # 判断用户输入的类型是否存在
    if payload_field not in payload:  # 不存在，直接返回
        return
    value = payload[payload_field]
    # 判断类型是否在字符串
    if isinstance(value, str):
        value = value.strip() or None  # 去除字符串两端的空白字符
    setattr(row, field, value)


def _set_secret_if_present(row: ModelProviderSetting, payload: dict) -> None:
    if "api_key" not in payload:
        return
    value = payload["api_key"]
    if isinstance(value, str):
        value = value.strip()
    if value:
        row.api_key = value


def _apply_payload(row: ModelProviderSetting, target_name: str, payload: dict) -> None:
    # 三种类型分开存储，因为字段不太一样
    if target_name == "text":
        _set_if_present(row, "base_url", payload, "base_url")
        _set_secret_if_present(row, payload)
        _set_if_present(row, "model", payload, "model")
        return
    _set_if_present(row, "provider", payload, "provider")
    _set_if_present(row, "base_url", payload, "base_url")
    _set_secret_if_present(row, payload)
    _set_if_present(row, "model", payload, "model")
    _set_if_present(row, "size", payload, "size")
    _set_if_present(row, "workspace_id", payload, "workspace_id")
    _set_if_present(row, "poll_interval_seconds", payload, "poll_interval_seconds")
    _set_if_present(row, "poll_max_attempts", payload, "poll_max_attempts")
    if target_name == "video":
        _set_if_present(row, "duration", payload, "duration")


# 2. 用户自定义大模型配置, 添加、修改
def update_model_settings(payload: dict, db: Session) -> dict:
    """
    :param payload: 用户传过来的数据，选的是什么模型
    :param db: 数据库
    :return:
    """
    # 遍历下用户穿过来的数据
    for target_name, model_target in TARGETS.items():
        # 判断下用户传过来的模型类型是否存在
        target_payload = payload.get(target_name)
        if not target_payload:  # 不存在，跳出本次循环，进入下一次
            continue
        # 存在，文本，图片，视频应该分开保存
        # 查询出数据库中和用户输入类型一致的数据，text/image/video,一般只取第一条数据即可，因为每次用户传过来的也只有一种类型而已
        row = db.scalars(
            select(ModelProviderSetting).where(ModelProviderSetting.target == model_target)
        ).first()
        # 不存在，执行添加操作
        if not row:
            row = ModelProviderSetting(target=model_target)
            db.add(row)  # 这里只是把target存储进去了，其他字段还没有
        # 将用户提交的数据保存到数据库中
        _apply_payload(row, target_name, target_payload)
    # 提交到数据库，数据库真正拥有数据了
    db.commit()
    return read_model_settings(db)


# 3. 返回大模型配置数据，调用时使用，api-key不需要脱敏
def get_runtime_settings(settings: Settings | None = None) -> Any:
    # 1. 获取配置文件数据
    settings = settings or get_settings()
    # 2. 读取数据库配置数据
    rows = _read_rows()  # 这里没有传db, 不传的话，也会自动创建数据库
    # 3. 获取三种类型合并后的配置数据
    text = _effective_text(settings, rows.get(ModelTarget.TEXT))
    image = _effective_image(settings, rows.get(ModelTarget.IMAGE))
    video = _effective_video(settings, rows.get(ModelTarget.VIDEO))
    # 运行态配置允许数据库覆盖环境变量，便于运营后台调整模型；未配置字段仍回退到部署环境。
    return SimpleNamespace(
        app_name=settings.app_name,
        database_url=settings.database_url,
        api_cors_origins=settings.api_cors_origins,
        llm_base_url=text.llm_base_url,
        llm_api_key=text.llm_api_key,
        llm_model=text.llm_model,
        image_provider=image.image_provider,
        image_base_url=image.image_base_url,
        image_api_key=image.image_api_key,
        image_model=image.image_model,
        image_size=image.image_size,
        image_workspace_id=image.image_workspace_id,
        image_poll_interval_seconds=image.image_poll_interval_seconds,
        image_poll_max_attempts=image.image_poll_max_attempts,
        video_provider=video.video_provider,
        video_base_url=video.video_base_url,
        video_api_key=video.video_api_key,
        video_model=video.video_model,
        video_size=video.video_size,
        video_duration=video.video_duration,
        video_workspace_id=video.video_workspace_id,
        video_poll_interval_seconds=video.video_poll_interval_seconds,
        video_poll_max_attempts=video.video_poll_max_attempts,
    )
