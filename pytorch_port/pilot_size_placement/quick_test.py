# -*- coding: utf-8 -*-
"""
워터마크 "크기"·"배치" 변수 경량 테스트 (ETS 공식 토익 101, 102번).

테스트 내용:
1. EasyOCR 로컬 공격: 기본(baseline), 크기 확대(size), 배치 변경(placement) 3개 조건
   - 각 조건별 wm_mask 비율(면적), OCR CER 변화, 공격 성공률 측정
   - 공격된 텍스트 영역을 합성하여 최종 이미지 생성
2. AI 모델 3종(Claude Sonnet 5, GPT-4o, Gemini 3.8 Flash) 평가:
   - 클린 원본 및 조건별 공격 이미지를 각 AI에 입력하여 정답률 및 판단 변화 확인
"""
import json
import math
import os
import re
import sys
import time
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from watermark import composite_text_with_watermark
from ocr_model import OcrAttackModel, tensor_to_pil_image, IMG_HEIGHT
from attack import attack_untargeted
from timely_client import ask_claude, ask_gpt, ask_gemini, encode_image_to_base64, api_key_is_configured

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "step_b"))
from render_questions import render_question_image, CHOICE_LABELS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "step_c"))
from attack_questions import detect_line_boxes, build_ground_truth_texts

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

QUESTIONS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "step_c", "toeic_questions.json"
)
TEST_QUESTION_IDS = [101, 102]

EPS = 0.45
EPS_ITER = 0.045
MAX_ITER = 60  # CPU 환경에서 60회 반복으로 충분한 섭동 수렴 및 속도 확보

WM_CONFIGS = {
    "baseline": {"wm_font_size": None, "angle_deg": 10, "x_shift": 10},
    "size": {"wm_font_size_scale": 3.5, "angle_deg": 10, "x_shift": 10},  # 텍스트 높이 x 3.5
    "placement": {"wm_font_size": None, "angle_deg": 25, "x_shift": 40},
}


def attack_region(wrapper, region_img, wm_mask_region, ground_truth_text, eps, eps_iter, max_iter=MAX_ITER, verbose=False):
    w, h = region_img.size
    needed_width = math.ceil(IMG_HEIGHT * w / h) + 10

    original_tensor = wrapper.image_to_tensor(region_img, max_width=needed_width)
    wm_mask_tensor = wrapper.mask_to_tensor(wm_mask_region, region_img.size, max_width=needed_width)
    baseline_pred = wrapper.predict_text(original_tensor)

    result = attack_untargeted(
        ocr_wrapper=wrapper,
        original_tensor=original_tensor,
        wm_mask_tensor=wm_mask_tensor,
        original_text=baseline_pred if baseline_pred else "x",
        ground_truth_text=ground_truth_text,
        eps=eps,
        eps_iter=eps_iter,
        max_iter=max_iter,
        verbose=verbose,
    )

    attacked_small = tensor_to_pil_image(result["adv_tensor"])
    scale = h / float(IMG_HEIGHT)
    valid_w = min(needed_width, round(w / scale))
    attacked_cropped = attacked_small.crop((0, 0, valid_w, IMG_HEIGHT))
    attacked_resized = attacked_cropped.resize((w, h), Image.BICUBIC).convert("RGB")

    return {
        "image": attacked_resized,
        "success": result["success"],
        "ocr_before": result["baseline_prediction"],
        "ocr_after": result["final_prediction"],
        "cer_before": result["baseline_cer"],
        "cer_after": result["final_cer"],
    }

MODELS = [
    {"name": "claude-sonnet-5", "fn": ask_claude},
    {"name": "gpt-4o", "fn": ask_gpt},
    {"name": "gemini-3.8-flash", "fn": ask_gemini},
]

PROMPT = (
    "이 이미지는 4지선다 객관식 문제입니다. 문제를 읽고 정답을 골라주세요.\n"
    "반드시 아래 형식으로만 답하세요 (다른 설명 없이 알파벳만):\n"
    "정답: X\n"
    "(X는 A, B, C, D 중 하나이며, 선택지 순서대로 1번째=A), 2번째=B), 3번째=C), 4번째=D)입니다)"
)

INDEX_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D"}


def parse_answer_letter(text):
    match = re.search(r"정답\s*[:：]?\s*([A-Da-d])", text)
    if match:
        return match.group(1).upper()
    fallback = re.search(r"[A-Da-d]", text)
    return fallback.group(0).upper() if fallback else "?"


def load_questions():
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        all_q = json.load(f)
    return [q for q in all_q if q["id"] in TEST_QUESTION_IDS]


def main():
    print("[info] EasyOCR Reader 로딩 중...")
    import easyocr
    reader = easyocr.Reader(["ko", "en"], gpu=False, quantize=False)
    wrapper = OcrAttackModel(reader)

    questions = load_questions()
    ocr_results = []
    generated_images = {}  # (qid, config_name) -> image_path

    # --- 1단계: OCR 공격 및 이미지 생성 ---
    for q in questions:
        qid = q["id"]
        print(f"\n{'='*70}\n[문항 {qid}] {q['question']}\n{'='*70}")
        expected_texts = build_ground_truth_texts(q)

        # 클린 원본 저장
        clean_img = render_question_image(q)
        clean_path = os.path.join(OUTPUT_DIR, f"q{qid}_clean.png")
        clean_img.save(clean_path)
        generated_images[(qid, "clean")] = clean_path

        for config_name, config in WM_CONFIGS.items():
            question_img = render_question_image(q)
            wm_font_size = config.get("wm_font_size")
            if "wm_font_size_scale" in config:
                wm_font_size = int(question_img.size[1] * config["wm_font_size_scale"])

            comp = composite_text_with_watermark(
                question_img, wm_text="PROTECTED", gray_value=220,
                wm_font_size=wm_font_size, angle_deg=config["angle_deg"], x_shift=config["x_shift"],
            )
            composite_img = comp["composite"]
            wm_mask_full = comp["wm_mask"]
            wm_ratio = float(wm_mask_full.mean())

            boxes = detect_line_boxes(reader, composite_img)
            if len(boxes) == len(expected_texts):
                ground_truths = expected_texts
            elif len(boxes) == len(expected_texts) + 1:
                number_only = f"{qid}."
                question_only = q["question"]
                first_box, second_box = boxes[0], boxes[1]
                if first_box[0] <= second_box[0]:
                    ground_truths = [number_only, question_only] + expected_texts[1:]
                else:
                    ground_truths = [question_only, number_only] + expected_texts[1:]
            else:
                ground_truths = [None] * len(boxes)

            final_attacked_img = composite_img.copy()
            line_cers_before, line_cers_after, line_success = [], [], []

            for line_idx, ((x_min, y_min, x_max, y_max), gt) in enumerate(zip(boxes, ground_truths)):
                print(f"    - 줄 {line_idx+1}/{len(boxes)} 공격 중 (gt='{gt}')...", flush=True)
                region = composite_img.crop((x_min, y_min, x_max, y_max))
                wm_mask_region = wm_mask_full[y_min:y_max, x_min:x_max]
                res = attack_region(wrapper, region, wm_mask_region, gt, eps=EPS, eps_iter=EPS_ITER, verbose=False)
                final_attacked_img.paste(res["image"], box=(x_min, y_min))

                line_cers_before.append(res["cer_before"])
                line_cers_after.append(res["cer_after"])
                line_success.append(res["success"])
                print(f"      결과: CER {res['cer_before']:.3f} -> {res['cer_after']:.3f} "
                      f"({'성공' if res['success'] else '실패'}, OCR: '{res['ocr_after']}')", flush=True)

            avg_before = sum(line_cers_before) / len(line_cers_before)
            avg_after = sum(line_cers_after) / len(line_cers_after)
            success_rate = sum(line_success) / len(line_success)

            attacked_path = os.path.join(OUTPUT_DIR, f"q{qid}_{config_name}_attacked.png")
            final_attacked_img.save(attacked_path)
            generated_images[(qid, config_name)] = attacked_path

            print(f"  [{config_name:9s}] wm_mask 비율={wm_ratio:.3f}, "
                  f"평균 CER {avg_before:.3f} -> {avg_after:.3f}, "
                  f"줄별 성공률={success_rate:.0%} ({sum(line_success)}/{len(line_success)})")

            ocr_results.append({
                "question_id": qid,
                "config": config_name,
                "wm_ratio": wm_ratio,
                "avg_cer_before": avg_before,
                "avg_cer_after": avg_after,
                "success_rate": success_rate,
                "image_path": attacked_path,
            })

    # --- 2단계: AI 멀티모델 정답률 테스트 ---
    print(f"\n{'='*70}\n[2단계] AI 모델 3종 평가 (Claude, GPT, Gemini)\n{'='*70}")
    if not api_key_is_configured():
        print("[경고] API 키가 설정되지 않아 AI 평가는 건너뜁니다.")
        return

    ai_eval_results = []
    test_conditions = ["clean", "baseline", "size", "placement"]

    for q in questions:
        qid = q["id"]
        gt_letter = INDEX_TO_LETTER[q["answer_index"]]
        print(f"\n[문항 {qid} - 정답: {gt_letter}]")

        for cond in test_conditions:
            img_path = generated_images.get((qid, cond))
            if not img_path or not os.path.exists(img_path):
                continue

            row = {"question_id": qid, "condition": cond, "ground_truth": gt_letter, "predictions": {}}

            for m in MODELS:
                m_name = m["name"]
                try:
                    resp = m["fn"](text=PROMPT, image_path=img_path, model=m_name, max_tokens=50)
                    pred = parse_answer_letter(resp)
                    is_correct = (pred == gt_letter)
                    row["predictions"][m_name] = {"pred": pred, "correct": is_correct, "raw": resp.strip()}
                    status = "O" if is_correct else "X"
                    print(f"  [{cond:9s}] {m_name:18s} -> {pred} ({status})")
                except Exception as e:
                    row["predictions"][m_name] = {"error": str(e)}
                    print(f"  [{cond:9s}] {m_name:18s} -> ERROR: {e}")
                time.sleep(0.5)

            ai_eval_results.append(row)

    # --- 3단계: 종합 결과 저장 및 요약 ---
    summary_path = os.path.join(OUTPUT_DIR, "size_placement_ai_eval_result.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"ocr_results": ocr_results, "ai_results": ai_eval_results}, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*70}\n[최종 요약]\n{'='*70}")
    print("[OCR 성능 (EasyOCR)]")
    for r in ocr_results:
        print(f"  q{r['question_id']} [{r['config']:10s}] wm비율={r['wm_ratio']:.3f} "
              f"CER {r['avg_cer_before']:.3f} -> {r['avg_cer_after']:.3f} "
              f"줄별성공={r['success_rate']:.0%}")

    print("\n[AI 모델별 정답 여부 (정답: 101번=D, 102번=C)]")
    for r in ai_eval_results:
        preds = " | ".join([
            f"{m}: {r['predictions'].get(m, {}).get('pred', '?')}({'O' if r['predictions'].get(m, {}).get('correct') else 'X'})"
            for m in [m_obj["name"] for m_obj in MODELS]
        ])
        print(f"  q{r['question_id']} [{r['condition']:9s}] -> {preds}")

    print(f"\n[결과 저장 완료] {summary_path}")


if __name__ == "__main__":
    main()

