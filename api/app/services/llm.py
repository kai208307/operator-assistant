"""
该模块 实现文本大模型调用 按照OpenAI协议规范编写调用代码  大文本模型均遵守OpenAI协议，图片及视频不遵守，每家有自己的规范
"""

import json
from typing import Any

import httpx

from app.core.config import Settings
from app.services.model_settings import get_runtime_settings


# 校验方法，判断llm配置信息是否完整
def is_llm_configured(settings: Settings | None = None) -> bool:
    settings = settings or get_runtime_settings()
    if not (settings.llm_base_url and settings.llm_api_key and settings.llm_model):
        return False
    return True


# llm调用方法
class LLMNotConfiguredError(RuntimeError):
    pass


class LLMResponseError(RuntimeError):
    pass


# 拼接下大模型请求地址 https://dashscope.aliyuncs.com/compatible-mode/v1
def _chat_completions(base_url: str) -> str:
    normalized = base_url.strip().rstrip("/")
    if normalized.endswith("/chat/completions"):
        return normalized
    return f"{normalized}/chat/completions"


def _post_chat_completions(
    settings: Settings, messages: list[dict[str, Any]], max_tokens: int, temperature: float
) -> dict[str, Any]:
    # 获取大模型调用地址,去自己拼一下吧
    url = _chat_completions(settings.llm_base_url or "")
    json: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": messages,
        "response_format": {
            "type": "json_object"
        },
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False
    }
    try:
        with httpx.Client(timeout=60) as client:
            response = client.post(
                url=url,
                headers={
                    "Authorization": f"Bearer {settings.llm_api_key}",
                    "Content-Type": "application/json",
                },
                json=json,
            )
            response.raise_for_status() # raise_for_status 成功返回200，失败会抛出异常，所以放在try except中

        data = response.json()
        return data

    except Exception:
        raise LLMResponseError("调用大模型失败")


def _parse_llm_result(response_json: dict[str, Any]) -> str:
    try:
        content = response_json["choices"][0]["message"]["content"]
        return content
    except Exception:
        raise LLMResponseError("request failed")


def create_json_chat_completion(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 1800,  # 最大token数量
    temperature: float = 0.3,  # 值越大，每次调用llm生成的答案越随机，每次都不一样
    settings: Settings | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:  # OpenAI返回的内容均统一为 [{content: {title: '内容'}}]
    """
    调用大语言模型，返回json格式的内容
    :param messages: 消息列表，每个消息是一个字典，包含role和content两个键，role可以是system、user、assistant，content是消息内容
    :param max_tokens: 最大token数量
    :param temperature: 温度参数，值越大，每次调用llm生成的答案越随机，每次都不一样
    :param settings: 配置
    :return: 大语言模型生成的内容，(具体content内容,llm调用后原始数据)
    """
    settings = settings or get_runtime_settings()
    # 判断llm配置是否完整
    if not is_llm_configured(settings):  # 配置信息不完整
        raise LLMNotConfiguredError("LLM  配置信息不完整")
    # 配置信息完整，开始调用llm
    response_json = _post_chat_completions(
        settings=settings, messages=messages, max_tokens=max_tokens, temperature=temperature
    )
    # 解析llm返回的结果
    content = _parse_llm_result(response_json)
    parsed_content = json.loads(content)
    # 元组： content内容  ,llm调用后原始数据
    return parsed_content, response_json

# 测试
if __name__ == '__main__':
    v1,v2= create_json_chat_completion(
        messages=[
            {"role": "user", "content": "你好"},
            {"role": "system", "content": "你是一个电商助手，响应数据始终保持json格式"}
        ]
    )
    print(v1,v2)
