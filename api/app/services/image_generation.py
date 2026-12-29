import json
import time
import uuid
from typing import Any

import httpx

from app.core.config import Settings, API_DIR
from app.models import CreativePlan, CreativePlanType
from app.services.model_settings import get_runtime_settings
from app.services.volcengine import parse_access_key_pair, signed_json_headers


# 自定义异常(异常情况)
class ImageGenerationNotConfiguredError(RuntimeError):
    pass


class ImageGenerationError(RuntimeError):
    pass


# 校验大模型配置文件内的数据是否完整，不完整的话无法执行以下操作
def is_image_generation_configured(settings: Settings | None = None) -> bool:
    # get_runtime_settings 获取数据库和配置文件的合并数据
    settings = settings or get_runtime_settings()
    # 缺一不可
    return (
        settings.image_provider
        and settings.image_base_url
        and settings.image_api_key
        and settings.image_model
    )


# 文生图，主入口方法，使用时调用即可
def _post_jimeng_json(payload: dict[str, Any], settings: Settings, action_name: str, version: str):
    # 1. 获取access key签名
    access_key, secret_key = parse_access_key_pair(settings.image_api_key)
    url = settings.image_base_url or "https://visual.volcengineapi.com"
    query = {"Action": action_name, "Version": version}
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    headers = signed_json_headers(
        access_key=access_key,
        secret_key=secret_key,
        method="POST",
        url=url,
        query=query,
        body=body,
    )

    # 2 发送请求
    try:
        with httpx.Client(timeout=120) as client:
            response = client.post(url=url, params=query, content=body, headers=headers)
            response.raise_for_status()
            data = response.json()
            code = data.get("code")
            if code != 10000:
                raise ImageGenerationError("fail")
            return data

    except Exception:
        raise ImageGenerationError("LLM fail")


# 最终返回task_id
def _create_jimeng_image_task(prompt: str, settings: Settings) -> str:
    width, height = _parse_image_size(settings.image_size)
    # 1. 组装请求参数
    payload: dict[str, Any] = {
        "req_key": settings.image_model,
        "prompt": prompt,
        "use_pre_llm": True,
        "seed": -1,  # 随机种子，作为确定扩散初始状态的基础，默认-1（随机）。若随机种子为相同正整数且其他参数均一致，则生成图片极大概率效果一致
        "width": width,
        "height": height,
    }
    # 2. 发送请求给即梦
    result = _post_jimeng_json(payload, settings, "CVSync2AsyncSubmitTask", "2022-08-31")
    task_id = _extract_jimeng_task_id(result)
    if not task_id:
        raise ImageGenerationError("Failed to extract task ID from Jimeng response")
    return task_id


# 轮询查询即梦AI生成图片任务是否完成
def _poll_jimeng_image_task(task_id: str, settings: Settings) -> dict[str, Any]:
    # 1. 拼接请求参数
    request_json = {
        "req_key": settings.image_model,
        "task_id": task_id,
        "req_json": json.dumps({"return_url": True}, ensure_ascii=False),
    }
    for _ in range(25):
        # 调用即梦AI查询接口 https://visual.volcengineapi.com?Action=CVSync2AsyncGetResult&Version=2022-08-31
        result = _post_jimeng_json(
            request_json,
            settings,
            "CVSync2AsyncGetResult",
            "2022-08-31",
        )
        # 任务状态
        status = _jimeng_status(result)
        image_url = _extract_jimeng_image_url(result)
        if status == "done" and image_url:
            return result
        if status in {"failed", "expired", "not_found"}:
            raise ImageGenerationError("Jimeng API returned an error")
        time.sleep(5)
    # 兜底
    raise ImageGenerationError("Jimeng image task fail")


def _extract_jimeng_image_url(data: dict[str, Any]) -> str:
    for container in (data.get("data"), data.get("Result"), data.get("output"), data):
        if isinstance(container, dict) and isinstance(container.get("task_id"), str):
            return container["task_id"]
    return ""


UPLOADS_DIR = API_DIR.parents[2] / "upload"
GENERATED_IMAGES_DIR = UPLOADS_DIR / "generated"


def _download_generate_image(image_url):
    # 创建目录
    GENERATED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    # 创建文件名称
    filename = f"main-image-plan-{uuid.uuid4().hex}.png"
    # 构建目录+文件名称完整路径
    path = GENERATED_IMAGES_DIR / filename
    try:
        with httpx.Client(timeout=120) as client:
            response = client.get(image_url)
            response.raise_for_status()
        # 写入到目录中
        path.write_bytes(response.content)
        return f"/uploads/generated/{filename}"
    except Exception:
        raise ImageGenerationError("fail")


def generate_main_image_asset(creative_plan: CreativePlan, *, settings: Settings | None = None):
    settings = settings or get_runtime_settings()
    # 1. 校验大模型配置文件内的数据是否完整
    if not is_image_generation_configured(settings):
        raise ImageGenerationNotConfiguredError("配置文件数据不完整")
    # 校验当前类型是否为文生图，其他类型，比如文生视频是不走这个方法的
    if creative_plan.type != CreativePlanType.MAIN_IMAGE:
        raise ImageGenerationError("当前方案不是主图方案")
    # 2. 组装生成图片的提示词
    prompt = _sanitize_image_prompt(_main_image_prompt(creative_plan))
    # 3. 调即梦AI图片模型生成图片，向即梦AI发起任务请求，即梦AI收到请求后，后台实现，返回当前任务id
    task_id = _create_jimeng_image_task(prompt, settings)
    # 4. 根据taskId轮询查询即梦AI生成图片的任务是否完成
    result = _poll_jimeng_image_task(task_id, settings)
    # 5. 从查询返回数据中获取图片下载地址（临时地址，有效期24H）
    image_url = _extract_jimeng_image_url(result)
    # 6 图片下载地址下载图片到服务器
    public_url = _download_generate_image(image_url)
    return {
        "provider": settings.image_provider,
        "model": settings.image_model,
        "size": settings.image_size,
        "prompt": prompt,
        "task_id": task_id,
        "source_url": image_url,
        "url": public_url,
        "created_at": int(time.time()),
    }


############################################ 以下是一些公共方法 ############################################
# 主流程提示词
def _main_image_prompt(creative_plan: CreativePlan):
    content = creative_plan.content or {}
    image_prompt = content.get("image_prompt", "").strip()
    prompt_parts = [
        f"电商商品主图，方案标题：{creative_plan.title}",
        f"主文案: {content.get('headline', '')}",
        f"副文案：{content.get('sub_headline', '')}",
        f"画面布局：{content.get('layout', '')}",
        f"视觉重点：{content.get('visual_focus', '')}",
        "干净背景，商品主体清晰，商业摄影质感，适合电商首图。",
    ]
    if image_prompt:
        prompt_parts.append(f"额外要求：{image_prompt}")

    return "\n".join(part for part in prompt_parts if part.strip())


# 去除中文字符，比如￥,中文引号，中文单引号等
def _sanitize_image_prompt(prompt: str) -> str:
    """清洗图片prompt，统一主流程中的格式、默认值和异常边界。"""
    # 按“输入归一化 → 业务校验 → 状态或持久化”推进，异常不得留下半完成结果。
    replacements = {
        "\u00a5": "yuan",
        "\uffe5": "yuan",
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2028": "\n",
        "\u2029": "\n",
    }
    for old, new in replacements.items():
        prompt = prompt.replace(old, new)

    return "".join(char for char in prompt if char in {"\n", "\t"} or ord(char) >= 32).strip()


def _parse_image_size(size: str) -> tuple[int, int]:
    """解析图片size，统一主流程中的格式、默认值和异常边界。"""
    # 按“输入归一化 → 业务校验 → 状态或持久化”推进，异常不得留下半完成结果。
    normalized = size.replace("*", "x").lower()
    parts = normalized.split("x", 1)
    if len(parts) != 2:
        return 1328, 1328
    try:
        width = int(parts[0])
        height = int(parts[1])
    except ValueError:
        return 1328, 1328
    return max(width, 1), max(height, 1)


def _provider_error_detail(response: httpx.Response) -> str:
    """供应商错误详情，统一主流程中的格式、默认值和异常边界。"""
    try:
        data = response.json()
    except ValueError:
        return response.text[:500]
    return str(data)[:500]


def _http_error_detail(message: str, exc: httpx.HTTPError) -> str:
    """HTTP错误详情，统一主流程中的格式、默认值和异常边界。"""
    return f"{message}: {type(exc).__name__}: {exc}"


# 提取jimeng任务id
def _extract_jimeng_task_id(data: dict[str, Any]) -> str:
    for container in (data.get("data"), data.get("Result"), data.get("output"), data):
        if isinstance(container, dict) and isinstance(container.get("task_id"), str):
            return container["task_id"]
    return ""


# jimeng状态
def _jimeng_status(data: dict[str, Any]) -> str:
    container = data.get("data")
    if isinstance(container, dict) and isinstance(container.get("status"), str):
        return container["status"].lower()
    if isinstance(data.get("status"), str):
        return data["status"].lower()
    return ""


# 提取jimeng图片URL
def _extract_jimeng_image_url(data: dict[str, Any]) -> str:
    containers = [data.get("data"), data.get("Result"), data.get("output"), data]
    for container in containers:
        if not isinstance(container, dict):
            continue
        for key in ("image_url", "url"):
            value = container.get(key)
            if isinstance(value, str) and value:
                return value
        for key in ("image_urls", "urls", "result_urls"):
            value = container.get(key)
            if isinstance(value, list) and value and isinstance(value[0], str):
                return value[0]
        binary_data = container.get("binary_data_base64")
        if isinstance(binary_data, list) and binary_data:
            raise ImageGenerationError("Jimeng returned base64 image data; set return_url=true.")
    return ""
