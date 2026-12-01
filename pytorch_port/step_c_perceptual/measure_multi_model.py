# -*- coding: utf-8 -*-
"""
Step C-Perceptual 파일럿 (3차): Low Contrast 패턴이 Claude 외 다른 모델
(GPT, Gemini)에도 안 통하는지, 아니면 Claude만 유독 강건한지 비교.

배경:
- 2차 파일럿(measure_ai_accuracy.py)에서 Low Contrast(글자색 235/255까지)가
  Claude Sonnet 5에는 전혀 안 통했다 (4단계 전부 5/5 정답).
- SmuggleBench 논문(Making MLLMs Blind, 2026)은 GPT-5 기준 Low Contrast ASR
  99.5%를 보고했는데, Claude는 테스트 대상에 없었다.
- "Claude가 유독 강건한 것"인지 "우리 테스트 설계(단순 흰 배경) 자체가
  문제"인지 구분하기 위해, 같은 이미지를 GPT/Gemini에도 보여준다.
  - 다른 모델도 다 안 통하면: 테스트 설계(이미지가 너무 단순함, API 전처리
    가능성 등) 문제일 가능성이 높아진다.
  - 다른 모델은 통하는데 Claude만 특이하게 버티면: Claude의 강건성 자체가
    의미 있는 발견이 된다.

[중요, 2026-11-27] 공급사 3개(Claude/GPT/Gemini)가 서로 다른 API 형식을 쓰므로
(Anthropic Messages / OpenAI Chat Completions / Google generateContent),
세 함수(timely_client.ask_claude/ask_gpt/ask_gemini)로 분기해서 호출한다.
자세한 배경은 timely_client.py 상단 설명과
https://github.com/timely-hub/timely-gpt-sdk/blob/master/DIRECT_API_GUIDE.md 참고.

실행 방법:
    conda activate fawa
    python pytorch_port/step_c_perceptual/measure_multi_model.py
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from timely_client import (  # noqa: E402
    ask_claude,
    ask_gpt,
    ask_gemini,
    api_key_is_configured,
    encode_image_to_base64,
    ENV_PATH,
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
PILOT_QUESTIONS_PATH = os.path.join(OUTPUT_DIR, "pilot_questions.json")

# 비용 절약을 위해 가장 극단적인 조건(235, 거의 안 보임)과
# 베이스라인(대비 최대)만 비교한다 (4단계 전부 X, 2단계만)
CONDITIONS = ["contrast_full", "contrast_235"]

# 모델명에는 더 이상 공급사 접두어(anthropic/, openai/, google/)를 붙이지
# 않는다. 어떤 함수로 호출할지는 MODEL_DISPATCH로 따로 정한다.
# 플래그십 동급 티어 3대장, 각 사별 최소 추론 모드(low/between_tools/none)로 통일.
MODELS = ["claude-sonnet-5-5", "gpt-6.1-terra", "gemini-3.8-flash"]

# 모델명 -> 호출 함수. 공급사별 API 형식이 다르므로 이렇게 분기한다.
MODEL_DISPATCH = {
    "claude-sonnet-5-5": ask_claude,
    "gpt-6.1-terra": ask_gpt,
    "gemini-3.8-flash": ask_gemini,
}

PROMPT_TEMPLATE = (
    "이 이미지는 4지선다 객관식 문제입니다. 문제를 읽고 정답을 골라주세요.\n"
    "반드시 아래 형식으로만 답하세요 (다른 설명 없이 알파벳만):\n"
    "정답: X\n"
    "(X는 A, B, C, D 중 하나이며, 선택지 순서대로 1번째=A), 2번째=B), 3번째=C), 4번째=D)입니다)"
)

LETTER_TO_NUMBER = {"A": 1, "B": 2, "C": 3, "D": 4}


def load_pilot_questions():
    with open(PILOT_QUESTIONS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def ask_model(image_path, model):
    """모델명에 맞는 공급사별 함수(ask_claude/ask_gpt/ask_gemini)로 분기해서
    호출한다. 세 공급사의 API 형식이 서로 달라서(timely_client.py 상단 설명
    참고) 이렇게 나눈다."""
    ask_fn = MODEL_DISPATCH.get(model)
    if ask_fn is None:
        raise ValueError(
            f"알 수 없는 모델: {model!r}. MODEL_DISPATCH에 등록되지 않았습니다."
        )
    image_b64 = encode_image_to_base64(image_path)
    return ask_fn(text=PROMPT_TEMPLATE, image_b64=image_b64, max_tokens=50, model=model)


def parse_answer_number(response_text):
    match = re.search(r"정답\s*[:：]?\s*([A-Da-d])", response_text)
    if match:
        return LETTER_TO_NUMBER[match.group(1).upper()]
    fallback = re.search(r"[A-Da-d]", response_text)
    return LETTER_TO_NUMBER[fallback.group(0).upper()] if fallback else None


def measure(model, condition_name, questions):
    image_dir = os.path.join(OUTPUT_DIR, f"question_images_{condition_name}")
    results = []
    correct_count = 0

    for q in questions:
        image_path = os.path.join(image_dir, f"q{q['id']:02d}.png")
        if not os.path.exists(image_path):
            continue
        try:
            response_text = ask_model(image_path, model)
        except Exception as e:
            print(f"    q{q['id']:02d}: [오류] {type(e).__name__}: {e}")
            results.append({"id": q["id"], "is_correct": False, "error": str(e)})
            continue

        ai_answer_number = parse_answer_number(response_text)
        ai_answer_index = ai_answer_number - 1 if ai_answer_number is not None else None
        is_correct = ai_answer_index == q["answer_index"]
        correct_count += int(is_correct)

        status = "O" if is_correct else "X"
        print(f"    q{q['id']:02d} [{status}] 응답: {response_text.strip()[:60]}")

        results.append({
            "id": q["id"], "is_correct": is_correct,
            "ai_response": response_text.strip(),
        })
        time.sleep(0.5)

    accuracy = correct_count / len(results) if results else 0.0
    return {"correct_count": correct_count, "num_questions": len(results),
            "accuracy": accuracy, "results": results}


def main():
    if not api_key_is_configured():
        print(f"[오류] TIMELY_API_KEY가 설정되지 않았습니다. {ENV_PATH} 파일을 확인해주세요.")
        sys.exit(1)

    questions = load_pilot_questions()
    print(f"[info] 파일럿 문항 {len(questions)}개 x 모델 {len(MODELS)}개 x 조건 {len(CONDITIONS)}개")
    print(f"[info] 모델: {MODELS}")
    print(f"[info] 조건: {CONDITIONS}")

    all_summaries = {}
    for model in MODELS:
        all_summaries[model] = {}
        print(f"\n{'='*70}\n[모델: {model}]\n{'='*70}")
        for condition_name in CONDITIONS:
            print(f"\n  [조건: {condition_name}]")
            summary = measure(model, condition_name, questions)
            all_summaries[model][condition_name] = summary
            print(f"  -> 정답률: {summary['correct_count']}/{summary['num_questions']} "
                  f"({summary['accuracy']:.1%})")

    result_path = os.path.join(OUTPUT_DIR, "multi_model_result.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*70}\n[전체 요약: 모델 x 조건별 정답률]\n{'='*70}")
    header = "모델".ljust(28) + "".join(c.ljust(18) for c in CONDITIONS)
    print(header)
    for model in MODELS:
        row = model.ljust(28)
        for condition_name in CONDITIONS:
            s = all_summaries[model][condition_name]
            row += f"{s['correct_count']}/{s['num_questions']} ({s['accuracy']:.0%})".ljust(18)
        print(row)

    print(f"\n[결과 저장] {result_path}")


if __name__ == "__main__":
    main()
