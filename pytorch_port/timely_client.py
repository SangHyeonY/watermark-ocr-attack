# -*- coding: utf-8 -*-
"""
Timely API(신버전, "Timely API" direct 모드) 호출 공통 헬퍼.

배경 (2026-11-25):
- 기존 "OpenAI 호환 모드"(.../bridge/openai)는 2026-11-18에 폐지되어 404/410만
  반환한다. Timely가 "Timely API"(direct 모드)로 전환했다.
  참고: https://github.com/timely-hub/timely-gpt-sdk/blob/master/DIRECT_API_GUIDE.md
- direct 모드는 "각 공급사의 공식 API 형식 그대로" 호출하는 방식이라, 모델
  계열(Claude/GPT/Gemini)마다 요청 형식이 전부 다르다. 그래서 공급사별로
  별도 함수(ask_claude / ask_gpt / ask_gemini)를 둔다.
    - Claude: Anthropic Messages 형식(/v1/messages), 이미지는
      {"type": "image", "source": {"type": "base64", ...}}.
    - GPT: OpenAI Chat Completions 형식(/chat/completions), 이미지는
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}.
      응답 길이 제한 파라미터는 "max_completion_tokens"를 쓴다 (예전
      "max_tokens"는 최신 GPT 모델에서 400 에러가 난다. OpenAI는
      "max_completion_tokens"를 구형 모델에도 하위호환으로 허용하므로, 이
      이름 하나만 쓰면 모든 GPT 모델에 안전하다).
    - Gemini: Google Gemini API 형식(generateContent), OpenAI 형식이 아니다.
      content 구조가 {"role":..., "parts": [...]}}로 다르고, 이미지는
      {"inline_data": {"mime_type": "image/png", "data": "..."}}, 응답 길이
      제한은 generationConfig.maxOutputTokens를 쓴다.
- 모델명에는 더 이상 공급사 접두어(anthropic/, openai/, google/)를 붙이지
  않는다. 공급사 공식 이름을 그대로 쓴다 (예: "claude-sonnet-5", "gpt-4o",
  "gemini-3.5-flash").
- 인증 키 형식도 바뀌었다 (tgpt_sk_... 형식의 새 "연동 키" 필요, 기존 키는
  새 시스템에서 401 "유효하지 않은 API 키입니다"로 거절됨). 세 공급사 모두
  같은 TIMELY_API_KEY 하나로 인증한다 (헤더 이름만 공급사별로 다름).

보안 주의: 이 모듈은 .env에서 키를 읽어오지만, 키 값 자체를 출력하거나
로그에 남기지 않는다.
"""
import base64
import os

import requests
from dotenv import load_dotenv

ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(ENV_PATH)

API_KEY = os.environ.get("TIMELY_API_KEY")
BASE_URL = os.environ.get("TIMELY_BASE_URL", "https://hello.timelyai.io/api/v2/chat/direct/anthropic")
MODEL = os.environ.get("TIMELY_MODEL", "claude-sonnet-5")
ANTHROPIC_VERSION = "2023-06-01"

# GPT(OpenAI 형식)와 Gemini(Google 형식)용 주소/기본 모델.
# 주의: OpenAI SDK는 baseURL 뒤에 "/v1"을 스스로 붙이지 않으므로 여기서는
# ".../direct/openai/v1"까지 포함해 둔다 (DIRECT_API_GUIDE.md 기준).
GPT_BASE_URL = os.environ.get("TIMELY_GPT_BASE_URL", "https://hello.timelyai.io/api/v2/chat/direct/openai/v1")
GPT_MODEL = os.environ.get("TIMELY_GPT_MODEL", "gpt-4o")

GEMINI_BASE_URL = os.environ.get("TIMELY_GEMINI_BASE_URL", "https://hello.timelyai.io/api/v2/chat/direct/google")
GEMINI_MODEL = os.environ.get("TIMELY_GEMINI_MODEL", "gemini-3.1-pro-preview")


def api_key_is_configured():
    """키가 실제로 설정되어 있는지 확인한다 (값 자체는 반환하지 않음)."""
    return bool(API_KEY) and API_KEY.strip() != "" and "여기에" not in API_KEY


def encode_image_to_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def encode_pil_image_to_base64(pil_image):
    import io
    buf = io.BytesIO()
    pil_image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def ask_claude(text, image_path=None, image_b64=None, max_tokens=60, model=None, timeout=60, thinking=False):
    """Claude(Timely API, Anthropic Messages 형식)에 텍스트(+선택적 이미지)를 보내고
    응답 텍스트를 반환한다.

    비용 메모 (2026-11-25): 이 모델은 복잡한 질문(예: 방정식 풀이)에 기본적으로
    "thinking"(내부 추론) 블록을 먼저 쓰는데, 거기서 토큰을 많이 써버리면
    max_tokens가 작을 때 실제 답변 텍스트가 전혀 안 나올 수 있다 (앞서
    pilot_targeted에서 실제로 겪은 문제). thinking=False(기본값)로 두면
    thinking을 꺼서 max_tokens를 훨씬 작게(60 정도) 써도 안전하고, 블랙박스
    탐색처럼 호출을 많이 해야 할 때 비용을 크게 줄인다. 모델이 더 깊은 추론을
    하길 원하면 thinking=True로 켜고 max_tokens도 충분히(300~500) 키워야 한다.

    Args:
        text: 사용자 질문 텍스트.
        image_path: 첨부할 이미지 파일 경로 (image_b64와 동시에 쓸 수 없음).
        image_b64: 이미 base64로 인코딩된 이미지 (PIL 이미지를 바로 보낼 때 유용).
        max_tokens: 응답 최대 토큰 수. thinking=False면 60 정도로도 충분하다.
        model: 모델명 (None이면 .env의 TIMELY_MODEL, 보통 "claude-sonnet-5").
        timeout: 요청 타임아웃(초).
        thinking: True면 내부 추론(thinking)을 허용 (토큰을 더 많이 쓰고
            max_tokens도 크게 줘야 함). False(기본값)면 비활성화해서 비용을 줄임.

    Returns:
        응답 텍스트 (여러 블록이면 이어붙임).

    Raises:
        RuntimeError: 키가 설정되지 않은 경우.
        requests.exceptions.HTTPError: HTTP 오류 응답인 경우.
    """
    if not api_key_is_configured():
        raise RuntimeError(
            f"TIMELY_API_KEY가 설정되지 않았습니다. {ENV_PATH} 파일을 확인해주세요."
        )

    content = []
    if image_path is not None:
        image_b64 = encode_image_to_base64(image_path)
    if image_b64 is not None:
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": image_b64},
        })
    content.append({"type": "text", "text": text})

    target_model = model or MODEL
    if thinking:
        thinking_cfg = {"type": "enabled", "budget_tokens": max(1024, max_tokens)}
    elif "5-5" in target_model or "5.5" in target_model:
        # Claude Sonnet 5.5 등 최신 모델은 disabled 대신 between_tools로 추론을 끈다.
        thinking_cfg = {"type": "between_tools"}
    else:
        thinking_cfg = {"type": "disabled"}

    payload = {
        "model": target_model,
        "max_tokens": max_tokens,
        "thinking": thinking_cfg,
        "messages": [{"role": "user", "content": content}],
    }
    headers = {
        "x-api-key": API_KEY,
        "anthropic-version": ANTHROPIC_VERSION,
        "Content-Type": "application/json",
    }
    url = f"{BASE_URL.rstrip('/')}/v1/messages"

    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()

    blocks = data.get("content", [])
    texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
    return "\n".join(texts)


def ask_gpt(text, image_path=None, image_b64=None, max_tokens=60, model=None, timeout=60, reasoning_effort="none"):
    """GPT(Timely API, OpenAI Chat Completions 형식)에 텍스트(+선택적 이미지)를
    보내고 응답 텍스트를 반환한다.

    주의: 응답 길이 제한은 "max_completion_tokens"로 보낸다. 최신 GPT 모델
    (gpt-6.1-sol, gpt-6.1-terra 등 추론형 계열)은 예전 이름인 "max_tokens"를
    보내면 400 "Unsupported parameter: 'max_tokens'" 오류가 난다.
    "max_completion_tokens"는 gpt-4o 같은 구형 모델에도 그대로 통하므로
    (OpenAI가 하위호환으로 허용), 분기 없이 이 이름 하나만 쓴다.

    추론 설정: OCR 적대적 공격 평가 시에는 모델이 깨진 글자를 문맥으로 보정하지
    못하도록 reasoning_effort="none"(기본값)으로 추론을 끈다. 필요 시 "low", "medium" 지정 가능.

    gpt-5.5-pro, gpt-5.3-codex는 Chat Completions가 아니라 Responses API로만
    호출 가능하다 (이 함수로 호출하면 404). 다른 모델을 쓰거나 Responses API용
    함수가 따로 필요하다.

    Args:
        text: 사용자 질문 텍스트.
        image_path: 첨부할 이미지 파일 경로 (image_b64와 동시에 쓸 수 없음).
        image_b64: 이미 base64로 인코딩된 이미지.
        max_tokens: 응답 최대 토큰 수 (내부적으로 max_completion_tokens로 전송).
        model: 모델명 (None이면 .env의 TIMELY_GPT_MODEL, 기본 "gpt-4o").
        timeout: 요청 타임아웃(초).
        reasoning_effort: 추론 모델(o3, gpt-6.1 등)의 추론 강도.
            "none"(기본값, 순수 비전 OCR 평가용), "low", "medium", "high".

    Returns:
        응답 텍스트.

    Raises:
        RuntimeError: 키가 설정되지 않은 경우.
        requests.exceptions.HTTPError: HTTP 오류 응답인 경우.
    """
    if not api_key_is_configured():
        raise RuntimeError(
            f"TIMELY_API_KEY가 설정되지 않았습니다. {ENV_PATH} 파일을 확인해주세요."
        )

    content = []
    if image_path is not None:
        image_b64 = encode_image_to_base64(image_path)
    if image_b64 is not None:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image_b64}"},
        })
    content.append({"type": "text", "text": text})

    payload = {
        "model": model or GPT_MODEL,
        "max_completion_tokens": max_tokens,
        "messages": [{"role": "user", "content": content}],
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    url = f"{GPT_BASE_URL.rstrip('/')}/chat/completions"

    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()

    choices = data.get("choices", [])
    if not choices:
        return ""
    return choices[0].get("message", {}).get("content") or ""


def ask_gemini(text, image_path=None, image_b64=None, max_tokens=60, model=None, timeout=60, thinking=False, thinking_level="low"):
    """Gemini(Timely API, Google Gemini generateContent 형식)에 텍스트
    (+선택적 이미지)를 보내고 응답 텍스트를 반환한다.

    주의: OpenAI/Anthropic과 요청 형식이 완전히 다르다 (messages가 아니라
    contents/parts 구조, 인증 헤더도 x-goog-api-key).

    비용/빈 응답 메모 (2026-11-30): Gemini 3.x Flash 계열은 기본적으로 답변
    전에 내부 "생각"(thinking) 토큰을 먼저 쓴다. max_tokens가 작으면(예: 20)
    생각만 하다가 max_tokens를 다 써버려서 실제 답변 텍스트가 하나도 없이
    끝나버린다. thinking=False(기본값)로 두면 thinkingBudget=0과 thinkingLevel="low"를
    전송하여 불필요한 사고 토큰 과금 및 문맥 보정을 방지한다.

    Args:
        text: 사용자 질문 텍스트.
        image_path: 첨부할 이미지 파일 경로 (image_b64와 동시에 쓸 수 없음).
        image_b64: 이미 base64로 인코딩된 이미지.
        max_tokens: 응답 최대 토큰 수 (generationConfig.maxOutputTokens로 전송).
        model: 모델명 (None이면 .env의 TIMELY_GEMINI_MODEL).
        timeout: 요청 타임아웃(초).
        thinking: True면 내부 생각(thinking)을 허용. False(기본값)면
            thinkingBudget=0/thinkingLevel="low"로 최소화하여 즉시 답변하게 한다.
        thinking_level: thinking=True일 때 추론 강도 ("low", "medium", "high").

    Returns:
        응답 텍스트 (여러 파트면 이어붙임).

    Raises:
        RuntimeError: 키가 설정되지 않은 경우.
        requests.exceptions.HTTPError: HTTP 오류 응답인 경우.
    """
    if not api_key_is_configured():
        raise RuntimeError(
            f"TIMELY_API_KEY가 설정되지 않았습니다. {ENV_PATH} 파일을 확인해주세요."
        )

    parts = []
    if image_path is not None:
        image_b64 = encode_image_to_base64(image_path)
    if image_b64 is not None:
        parts.append({"inline_data": {"mime_type": "image/png", "data": image_b64}})
    parts.append({"text": text})

    generation_config = {"maxOutputTokens": max_tokens}
    if not thinking:
        # Gemini 3.8 Flash 등 최신 모델은 thinkingLevel을 지원하며,
        # thinking_level과 thinking_budget은 동시에 지정할 수 없다 (400 오류).
        # 안내 지침대로 최소 추론 단계인 "low"로 지정하여 불필요한 사고 토큰을 막는다.
        generation_config["thinkingConfig"] = {"thinkingLevel": "low"}
    elif thinking_level is not None:
        generation_config["thinkingConfig"] = {"thinkingLevel": thinking_level}

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": generation_config,
    }
    headers = {
        "x-goog-api-key": API_KEY,
        "Content-Type": "application/json",
    }
    model_name = model or GEMINI_MODEL
    url = f"{GEMINI_BASE_URL.rstrip('/')}/v1beta/models/{model_name}:generateContent"

    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()

    candidates = data.get("candidates", [])
    if not candidates:
        return ""
    result_parts = candidates[0].get("content", {}).get("parts", [])
    texts = [p.get("text", "") for p in result_parts if "text" in p]
    return "\n".join(texts)
