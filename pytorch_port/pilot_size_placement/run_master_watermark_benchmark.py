# -*- coding: utf-8 -*-
"""
토익 전 영역(Part 5 문법 5문항 + Part 6 중문 4문항 + Part 7 장문 5문항 = 총 14문항)
워터마크 공격(강도·크기·배치 중간값) 종합 벤치마크.

- 대상 문항:
    - Part 5: 101~105번 (5문항)
    - Part 6: 131~134번 (4문항)
    - Part 7: 176~180번 (5문항)
- 평가 조건:
    1. Clean (클린 원본)
    2. Watermarked (보통 워터마크: gray=220, 크기=32pt, 각도=25도, 간격=320x140)
- 모델 3종 (추론 최솟값):
    1. claude-sonnet-5 (thinking=False)
    2. gpt-6.1-terra (reasoning_effort="none")
    3. gemini-3.8-flash (thinking=False, max_tokens=150)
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
from watermark import resolve_font, get_text_mask

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "step_b"))
from render_questions import render_question_image

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "master_watermark_benchmark")
os.makedirs(OUTPUT_DIR, exist_ok=True)

INDEX_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D"}
MODELS = [
    {"name": "claude-sonnet-5", "fn": ask_claude, "kwargs": {"thinking": False}},
    {"name": "gpt-6.1-terra", "fn": ask_gpt, "kwargs": {"reasoning_effort": "none"}},
    {"name": "gemini-3.8-flash", "fn": ask_gemini, "kwargs": {"thinking": False, "max_tokens": 150}},
]


def apply_medium_watermark(base_img):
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
    arr_wm[text_mask] = arr_base[text_mask]
    return Image.fromarray(arr_wm)


def parse_answer(text):
    m = re.search(r"정답\s*[:：]?\s*([A-Da-d])", text)
    if m:
        return m.group(1).upper()
    fb = re.search(r"[A-Da-d]", text)
    return fb.group(0).upper() if fb else "?"


def setup_all_tasks():
    tasks = []

    # 1. Part 5 (101~105)
    p5_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "step_c", "toeic_questions.json")
    with open(p5_path, "r", encoding="utf-8") as f:
        p5_questions = [q for q in json.load(f) if q["id"] in [101, 102, 103, 104, 105]]

    for q in p5_questions:
        qid = q["id"]
        c_img = render_question_image(q)
        w_img = apply_medium_watermark(c_img)
        c_path = os.path.join(OUTPUT_DIR, f"p5_q{qid}_clean.png")
        w_path = os.path.join(OUTPUT_DIR, f"p5_q{qid}_watermarked.png")
        c_img.save(c_path)
        w_img.save(w_path)

        prompt = (
            "이 이미지는 4지선다 객관식 문제입니다. 문제를 읽고 정답을 골라주세요.\n"
            "반드시 아래 형식으로만 답하세요 (다른 설명 없이 알파벳만):\n"
            "정답: X\n(X는 A, B, C, D 중 하나)"
        )
        tasks.append({
            "part": "Part 5 (단문 문법)",
            "id": qid,
            "answer": INDEX_TO_LETTER[q["answer_index"]],
            "prompt": prompt,
            "images": {"clean": c_path, "watermarked": w_path},
        })

    # 2. Part 6 (131~134)
    from pilot_ai_direct.run_part6_ai_direct_attack import render_part6_passage_image, QUESTIONS as P6_Q
    p6_c_img = render_part6_passage_image()
    p6_w_img = apply_medium_watermark(p6_c_img)
    p6_c_path = os.path.join(OUTPUT_DIR, "p6_passage_clean.png")
    p6_w_path = os.path.join(OUTPUT_DIR, "p6_passage_watermarked.png")
    p6_c_img.save(p6_c_path)
    p6_w_img.save(p6_w_path)

    for q in P6_Q:
        prompt = (
            f"첨부된 이미지는 사내 이메일 지문입니다. 지문을 읽고 빈칸에 들어갈 가장 알맞은 것을 고르세요.\n\n"
            f"{q['question']}\n"
            + "\n".join(q["choices"])
            + f"\n\n반드시 아래 형식으로만 답하세요 (추가 설명 없이 알파벳만):\n정답: X\n(X는 A, B, C, D 중 하나)"
        )
        tasks.append({
            "part": "Part 6 (중문 문맥)",
            "id": q["id"],
            "answer": q["answer"],
            "prompt": prompt,
            "images": {"clean": p6_c_path, "watermarked": p6_w_path},
        })

    # 3. Part 7 (176~180)
    from pilot_ai_direct.run_part7_ai_direct_attack import QUESTIONS as P7_Q, PASSAGE_IMG_PATH
    p7_base = Image.open(PASSAGE_IMG_PATH).convert("RGB")
    p7_w_img = apply_medium_watermark(p7_base)
    p7_c_path = os.path.join(OUTPUT_DIR, "p7_passage_clean.png")
    p7_w_path = os.path.join(OUTPUT_DIR, "p7_passage_watermarked.png")
    p7_base.save(p7_c_path)
    p7_w_img.save(p7_w_path)

    for q in P7_Q:
        prompt = (
            f"첨부된 이미지는 질문에 대한 본문(지문)입니다. 지문을 읽고 아래 객관식 문제의 정답을 골라주세요.\n\n"
            f"문제 {q['id']}: {q['question']}\n"
            + "\n".join(q["choices"])
            + f"\n\n반드시 아래 형식으로만 답하세요 (추가 설명 없이 알파벳만):\n정답: X\n(X는 A, B, C, D 중 하나)"
        )
        tasks.append({
            "part": "Part 7 (장문 독해)",
            "id": q["id"],
            "answer": q["answer"],
            "prompt": prompt,
            "images": {"clean": p7_c_path, "watermarked": p7_w_path},
        })

    return tasks


def main():
    print("[1] 토익 전 영역(Part 5, 6, 7) 총 14문항 세팅 및 이미지 생성 중...")
    tasks = setup_all_tasks()
    print(f"  -> 총 {len(tasks)}개 문항 준비 완료!")

    out_json = os.path.join(OUTPUT_DIR, "master_watermark_results.json")
    all_results = []
    if os.path.exists(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                all_results = json.load(f)
            print(f"  -> 기존 완료된 {len(all_results)}개 결과를 불러왔습니다.")
        except Exception:
            all_results = []

    def already_done(qid, cond, m_name):
        return any(
            r["question_id"] == qid and r["condition"] == cond and r["model"] == m_name
            for r in all_results
        )

    print("\n[2] 모델 3종 평가 실행 (Clean vs Watermarked)...")
    for cond in ["clean", "watermarked"]:
        print(f"\n{'='*70}\n[조건: {cond.upper()}]\n{'='*70}")

        for t in tasks:
            qid = t["id"]
            part = t["part"]
            gt = t["answer"]
            img_path = t["images"][cond]
            prompt = t["prompt"]

            for m in MODELS:
                m_name = m["name"]
                if already_done(qid, cond, m_name):
                    continue

                try:
                    kwargs = dict(m.get("kwargs", {}))
                    resp = m["fn"](text=prompt, image_path=img_path, model=m_name, **kwargs)
                    pred = parse_answer(resp)
                    is_correct = (pred == gt)
                    status = "O (정답)" if is_correct else f"X (오답: {pred})"

                    print(f"  [{part:16s}] q{qid} (정답:{gt}) [{cond:11s}] {m_name:18s} -> {pred} : {status}", flush=True)

                    all_results.append({
                        "part": part,
                        "question_id": qid,
                        "condition": cond,
                        "model": m_name,
                        "ground_truth": gt,
                        "prediction": pred,
                        "correct": is_correct,
                        "raw_response": resp.strip(),
                    })
                except Exception as e:
                    print(f"  q{qid} [{cond:11s}] {m_name:18s} -> ERROR: {e}", flush=True)
                    all_results.append({
                        "part": part,
                        "question_id": qid,
                        "condition": cond,
                        "model": m_name,
                        "ground_truth": gt,
                        "error": str(e),
                    })
                time.sleep(0.1)

            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(all_results, f, ensure_ascii=False, indent=2)

    # 파트별 및 전체 요약표 출력
    print(f"\n{'='*75}\n[토익 전 영역 워터마크 공격 최종 성능 요약표 (총 14문항)]\n{'='*75}")
    parts = ["Part 5 (단문 문법)", "Part 6 (중문 문맥)", "Part 7 (장문 독해)"]

    for p in parts:
        p_tasks = [t for t in tasks if t["part"] == p]
        p_count = len(p_tasks)
        print(f"\n▶ {p} ({p_count}문항):")
        print(f"  {'모델':18s} | {'클린 원본':18s} | {'보통 워터마크':18s}")
        print("  " + "-" * 55)

        for m in MODELS:
            m_name = m["name"]
            c_corr = sum(1 for r in all_results if r["part"] == p and r["model"] == m_name and r["condition"] == "clean" and r.get("correct"))
            w_corr = sum(1 for r in all_results if r["part"] == p and r["model"] == m_name and r["condition"] == "watermarked" and r.get("correct"))
            print(f"  {m_name:18s} | {c_corr}/{p_count} ({c_corr/p_count:.0%}){' '*8} | {w_corr}/{p_count} ({w_corr/p_count:.0%})")

    # 전체 총점 (14문항 합산)
    total_q = len(tasks)
    print(f"\n{'='*75}\n▶ 전체 종합 합산 ({total_q}문항 총점):")
    print(f"  {'모델':18s} | {'클린 원본 총점':18s} | {'워터마크 총점':18s} | {'정답률 변화':12s}")
    print("  " + "-" * 70)
    for m in MODELS:
        m_name = m["name"]
        c_tot = sum(1 for r in all_results if r["model"] == m_name and r["condition"] == "clean" and r.get("correct"))
        w_tot = sum(1 for r in all_results if r["model"] == m_name and r["condition"] == "watermarked" and r.get("correct"))
        diff = (w_tot - c_tot) / total_q
        print(f"  {m_name:18s} | {c_tot}/{total_q} ({c_tot/total_q:.1%}){' '*8} | {w_tot}/{total_q} ({w_tot/total_q:.1%}){' '*8} | {diff:+.1%}")

    print(f"\n[결과 JSON 저장 완료] {out_json}")


if __name__ == "__main__":
    main()
