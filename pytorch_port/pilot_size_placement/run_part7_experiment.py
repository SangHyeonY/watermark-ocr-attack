# -*- coding: utf-8 -*-
"""
토익 Part 7 (176~180번 다중 지문 독해) 실험.
조건:
- 지문 이미지: 클린 원본(clean) vs 보통 워터마크(watermarked)
- AI 3종: claude-haiku-4-5, gpt-6.1-terra, gemini-3.8-flash
- 추론 모드(Reasoning/Thinking) 비활성화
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
from watermark import get_text_mask, resolve_font

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "part7")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PASSAGE_IMG_PATH = "/tmp/opencode/p18_passage.png"

QUESTIONS = [
    {
        "id": 176,
        "question": "According to the advertisement, why should customers visit the Business Audio Pro Web site?",
        "choices": [
            "A) To hear voice samples",
            "B) To add a new phone number",
            "C) To submit a credit card payment",
            "D) To request recording equipment",
        ],
        "answer": "A",
    },
    {
        "id": 177,
        "question": "What is suggested about Business Audio Pro?",
        "choices": [
            "A) It fills orders once a week.",
            "B) It advertises in the newspaper.",
            "C) It specializes in data-processing services.",
            "D) It has recently expanded its business.",
        ],
        "answer": "B",
    },
    {
        "id": 178,
        "question": "Who most likely is Ms. Annesly?",
        "choices": [
            "A) An actor",
            "B) A script writer",
            "C) A sales associate",
            "D) A business owner",
        ],
        "answer": "D",
    },
    {
        "id": 179,
        "question": "What service does Ms. Annesly NOT request from Business Audio Pro?",
        "choices": [
            "A) Professional voice talent",
            "B) On-hold messages",
            "C) Customized script writing",
            "D) Multilingual voice production",
        ],
        "answer": "C",
    },
    {
        "id": 180,
        "question": "What will Ms. Annesly most likely do within 24 hours?",
        "choices": [
            "A) Meet with an actor",
            "B) Visit a recording studio",
            "C) Write a script",
            "D) Speak with a representative",
        ],
        "answer": "D",
    },
]

MODELS = [
    {"name": "claude-haiku-4-5", "fn": ask_claude, "kwargs": {"thinking": False}},
    {"name": "gpt-6.1-terra", "fn": ask_gpt, "kwargs": {"reasoning_effort": "none"}},
    {"name": "gemini-3.8-flash", "fn": ask_gemini, "kwargs": {"thinking": False, "max_tokens": 150}},
]


def create_images():
    base_img = Image.open(PASSAGE_IMG_PATH).convert("RGB")
    clean_path = os.path.join(OUTPUT_DIR, "passage_clean.png")
    base_img.save(clean_path)

    w, h = base_img.size
    text_mask = get_text_mask(np.array(base_img.convert("L")))
    arr_base = np.array(base_img)

    font_path = resolve_font(None)
    font = ImageFont.truetype(font_path, 32)
    wm_text = "PROTECTED"

    temp_img = Image.new("RGBA", (1, 1))
    temp_draw = ImageDraw.Draw(temp_img)
    bbox = temp_draw.textbbox((0, 0), wm_text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    pad = 20
    stamp = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (255, 255, 255, 0))
    s_draw = ImageDraw.Draw(stamp)
    s_draw.text((pad - bbox[0], pad - bbox[1]), wm_text, fill=(220, 220, 220, 255), font=font)
    stamp_rot = stamp.rotate(25, resample=Image.BICUBIC, expand=True)

    bg = Image.new("RGB", (w, h), (255, 255, 255))
    step_x, step_y = 320, 140
    for row_idx, y_pos in enumerate(range(-50, h + 150, step_y)):
        x_offset = (step_x // 2) if (row_idx % 2 == 1) else 0
        for x_pos in range(-150 + x_offset, w + 200, step_x):
            bg.paste(stamp_rot, (x_pos, y_pos), stamp_rot)

    arr_wm = np.array(bg)
    arr_wm[text_mask] = arr_base[text_mask]  # 글자 영역 완전 보존
    wm_img = Image.fromarray(arr_wm)
    wm_path = os.path.join(OUTPUT_DIR, "passage_watermarked.png")
    wm_img.save(wm_path)

    return clean_path, wm_path


def parse_answer(text):
    match = re.search(r"정답\s*[:：]?\s*([A-Da-d])", text)
    if match:
        return match.group(1).upper()
    fallback = re.search(r"[A-Da-d]", text)
    return fallback.group(0).upper() if fallback else "?"


def main():
    print("[1] 지문 이미지(클린 및 보통 워터마크) 준비 중...")
    clean_path, wm_path = create_images()
    print(f"  - 클린 지문: {clean_path}")
    print(f"  - 워터마크 지문: {wm_path}")

    conditions = [
        {"name": "clean", "path": clean_path},
        {"name": "watermarked", "path": wm_path},
    ]

    all_results = []

    print("\n[2] AI 모델 3종 평가 시작 (추론 모드 비활성화)...")
    for cond in conditions:
        cond_name = cond["name"]
        img_path = cond["path"]
        print(f"\n{'='*70}\n[조건: {cond_name.upper()}]\n{'='*70}")

        for q in QUESTIONS:
            qid = q["id"]
            gt = q["answer"]
            prompt = (
                f"첨부된 이미지는 질문에 대한 본문(지문)입니다. 지문을 읽고 아래 객관식 문제의 정답을 골라주세요.\n\n"
                f"문제 {qid}: {q['question']}\n"
                + "\n".join(q["choices"])
                + "\n\n반드시 아래 형식으로만 답하세요 (추가 설명 없이):\n정답: X\n(X는 A, B, C, D 중 하나)"
            )

            for m in MODELS:
                m_name = m["name"]
                try:
                    kwargs = dict(m.get("kwargs", {}))
                    resp = m["fn"](text=prompt, image_path=img_path, model=m_name, **kwargs)
                    pred = parse_answer(resp)
                    is_correct = (pred == gt)
                    status = "O" if is_correct else "X"
                    print(f"  q{qid} [{cond_name:11s}] {m_name:18s} -> {pred} ({status}, 정답:{gt})")
                    all_results.append({
                        "question_id": qid,
                        "condition": cond_name,
                        "model": m_name,
                        "ground_truth": gt,
                        "prediction": pred,
                        "correct": is_correct,
                        "raw_response": resp.strip(),
                    })
                except Exception as e:
                    print(f"  q{qid} [{cond_name:11s}] {m_name:18s} -> ERROR: {e}")
                    all_results.append({
                        "question_id": qid,
                        "condition": cond_name,
                        "model": m_name,
                        "ground_truth": gt,
                        "error": str(e),
                    })
                time.sleep(0.3)

    out_json = os.path.join(OUTPUT_DIR, "part7_eval_result.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*70}\n[Part 7 최종 종합 요약]\n{'='*70}")
    for m in MODELS:
        m_name = m["name"]
        c_acc = sum(1 for r in all_results if r["model"] == m_name and r["condition"] == "clean" and r.get("correct"))
        w_acc = sum(1 for r in all_results if r["model"] == m_name and r["condition"] == "watermarked" and r.get("correct"))
        print(f"  {m_name:18s} | 클린 원본: {c_acc}/5 ({c_acc/5:.0%}) | 워터마크: {w_acc}/5 ({w_acc/5:.0%})")
    print(f"\n[결과 파일 저장 완료] {out_json}")


if __name__ == "__main__":
    main()
