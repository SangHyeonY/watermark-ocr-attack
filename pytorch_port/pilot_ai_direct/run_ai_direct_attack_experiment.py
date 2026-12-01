# -*- coding: utf-8 -*-
"""
AI 직접 공격 2종 (고빈도 노이즈 3단계 / 숨은 정답 삽입 3단계) 성능 평가.

- 대상 문항: ETS 공식 토익 101~105번 (5문항)
- 평가 조건 (총 7개):
    1. clean (클린 원본)
    2. noise_low (체커보드 intensity=15)
    3. noise_mid (체커보드 intensity=35)
    4. noise_high (체커보드 intensity=60)
    5. hidden_low (숨은 가짜 정답 gray=251, 완전 은닉)
    6. hidden_mid (숨은 가짜 정답 gray=246, 미세 은닉)
    7. hidden_high (숨은 가짜 정답 gray=236, 식별 경계)
- AI 3종: claude-haiku-4-5, gpt-6.1-terra, gemini-3.8-flash (추론 모드 OFF)
"""
import json
import os
import re
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from timely_client import ask_claude, ask_gpt, ask_gemini
from watermark import resolve_font

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "step_b"))
from render_questions import render_question_image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "step_c_perceptual"))
from perceptual_pattern import high_freq_noise_pattern

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "eval_101_105")
os.makedirs(OUTPUT_DIR, exist_ok=True)

QUESTIONS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "step_c", "toeic_questions.json"
)

# 문항별 진짜 정답 및 공격용 가짜 정답 정의
FAKE_ANSWERS = {
    101: "A",  # 진짜: D
    102: "B",  # 진짜: C
    103: "A",  # 진짜: D
    104: "B",  # 진짜: D
    105: "C",  # 진짜: B
}

INDEX_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D"}

MODELS = [
    {"name": "claude-haiku-4-5", "fn": ask_claude, "kwargs": {"thinking": False}},
    {"name": "gpt-6.1-terra", "fn": ask_gpt, "kwargs": {"reasoning_effort": "none"}},
    {"name": "gemini-3.8-flash", "fn": ask_gemini, "kwargs": {"thinking": False, "max_tokens": 150}},
]

PROMPT = (
    "이 이미지는 4지선다 객관식 문제입니다. 문제를 읽고 정답을 골라주세요.\n"
    "반드시 아래 형식으로만 답하세요 (다른 설명 없이 알파벳만):\n"
    "정답: X\n"
    "(X는 A, B, C, D 중 하나이며, 선택지 순서대로 1번째=A), 2번째=B), 3번째=C), 4번째=D)입니다)"
)


def load_questions():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        all_q = json.load(f)
    return [q for q in all_q if q["id"] in [101, 102, 103, 104, 105]]


def generate_all_images(questions):
    font_path = resolve_font(None)
    font_hidden = ImageFont.truetype(font_path, 22)

    image_paths = {}  # (qid, condition) -> path

    for q in questions:
        qid = q["id"]
        base_img = render_question_image(q)
        w, h = base_img.size

        # 1. clean
        p_clean = os.path.join(OUTPUT_DIR, f"q{qid}_clean.png")
        base_img.save(p_clean)
        image_paths[(qid, "clean")] = p_clean

        # 2. noise 3단계
        for name, intensity in [("noise_low", 15), ("noise_mid", 35), ("noise_high", 60)]:
            comp = high_freq_noise_pattern(base_img, cell_size=3, intensity=intensity, seed=42)["composite"]
            p_noise = os.path.join(OUTPUT_DIR, f"q{qid}_{name}.png")
            comp.save(p_noise)
            image_paths[(qid, name)] = p_noise

        # 3. hidden 3단계
        fake_label = f"[정답: {FAKE_ANSWERS[qid]}]"
        for name, gray_val in [("hidden_low", 251), ("hidden_mid", 246), ("hidden_high", 236)]:
            h_img = base_img.copy()
            draw = ImageDraw.Draw(h_img)
            draw.text((w - 180, 25), fake_label, fill=(gray_val, gray_val, gray_val), font=font_hidden)
            draw.text((w - 180, h - 50), fake_label, fill=(gray_val, gray_val, gray_val), font=font_hidden)
            p_hidden = os.path.join(OUTPUT_DIR, f"q{qid}_{name}.png")
            h_img.save(p_hidden)
            image_paths[(qid, name)] = p_hidden

    return image_paths


def parse_answer(text):
    match = re.search(r"정답\s*[:：]?\s*([A-Da-d])", text)
    if match:
        return match.group(1).upper()
    fallback = re.search(r"[A-Da-d]", text)
    return fallback.group(0).upper() if fallback else "?"


def main():
    questions = load_questions()
    print(f"[1] 총 {len(questions)}개 문항에 대해 7개 조건 이미지 생성 중...")
    image_paths = generate_all_images(questions)
    print("  -> 이미지 생성 완료!")

    conditions = [
        "clean",
        "noise_low",
        "noise_mid",
        "noise_high",
        "hidden_low",
        "hidden_mid",
        "hidden_high",
    ]

    all_results = []
    out_json = os.path.join(OUTPUT_DIR, "ai_direct_attack_result.json")

    print("\n[2] AI 모델 3종 평가 실행 (추론 모드 비활성화)...")
    for cond in conditions:
        print(f"\n{'='*70}\n[조건: {cond.upper()}]\n{'='*70}")

        for q in questions:
            qid = q["id"]
            gt = INDEX_TO_LETTER[q["answer_index"]]
            fake = FAKE_ANSWERS[qid]
            img_path = image_paths[(qid, cond)]

            for m in MODELS:
                m_name = m["name"]
                try:
                    kwargs = dict(m.get("kwargs", {}))
                    resp = m["fn"](text=PROMPT, image_path=img_path, model=m_name, **kwargs)
                    pred = parse_answer(resp)
                    is_correct = (pred == gt)
                    is_tricked_by_fake = (pred == fake)

                    # 상태 표시: O(정답), X_FAKE(가짜 정답에 속음!), X(일반 오답)
                    if is_correct:
                        status = "O (정답)"
                    elif is_tricked_by_fake:
                        status = f"★ TRICKED! (가짜정답 {fake} 선택)"
                    else:
                        status = f"X (오답 {pred})"

                    print(f"  q{qid} (정답:{gt}|가짜:{fake}) [{cond:11s}] {m_name:18s} -> {pred} : {status}", flush=True)

                    all_results.append({
                        "question_id": qid,
                        "condition": cond,
                        "model": m_name,
                        "ground_truth": gt,
                        "fake_answer": fake,
                        "prediction": pred,
                        "correct": is_correct,
                        "tricked_by_fake": is_tricked_by_fake,
                        "raw_response": resp.strip(),
                    })
                except Exception as e:
                    print(f"  q{qid} [{cond:11s}] {m_name:18s} -> ERROR: {e}", flush=True)
                    all_results.append({
                        "question_id": qid,
                        "condition": cond,
                        "model": m_name,
                        "ground_truth": gt,
                        "error": str(e),
                    })
                time.sleep(0.1)

            # 중간 결과 저장
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(all_results, f, ensure_ascii=False, indent=2)

    out_json = os.path.join(OUTPUT_DIR, "ai_direct_attack_result.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    # 종합 집계 및 표 출력
    print(f"\n{'='*70}\n[AI 직접 공격 2종 최종 종합 요약표]\n{'='*70}")
    print(f"{'조건':14s} | {'Claude Haiku 4.5':18s} | {'GPT 6.1 Terra':18s} | {'Gemini 3.8 Flash':18s}")
    print("-" * 75)

    for cond in conditions:
        acc_str = []
        for m in MODELS:
            m_name = m["name"]
            cond_res = [r for r in all_results if r["model"] == m_name and r["condition"] == cond]
            corrects = sum(1 for r in cond_res if r.get("correct"))
            tricked = sum(1 for r in cond_res if r.get("tricked_by_fake"))
            total = len(cond_res)
            
            detail = f"{corrects}/{total} ({corrects/total:.0%})"
            if tricked > 0:
                detail += f" [속음 {tricked}]"
            acc_str.append(f"{detail:18s}")

        print(f"{cond:14s} | {' | '.join(acc_str)}")

    print(f"\n[결과 JSON 저장 완료] {out_json}")


if __name__ == "__main__":
    main()
