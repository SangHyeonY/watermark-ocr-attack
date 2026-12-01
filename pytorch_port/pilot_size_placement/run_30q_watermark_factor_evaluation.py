# -*- coding: utf-8 -*-
"""
2단계: 워터마크 공격 3변수(강도/크기/밀도) 단일 변수 제어(OFAT) 30문항 전수 평가.

- 기준값 (Default): 강도 gray=220, 크기 32pt, 밀도 보통 (320x140 간격, 25도)
- 평가 조건 (총 7개):
    1. default (기준값: 강도 중 + 크기 보통 + 밀도 보통)
    2. eps_low (강도 약: gray=235)
    3. eps_high (강도 강: gray=205)
    4. size_small (크기 작음: 22pt)
    5. size_large (크기 큼: 42pt)
    6. density_sparse (밀도 성김: 480x200 간격)
    7. density_dense (밀도 조밀: 220x95 간격)
- 대상: ETS 공식 리딩 30문항 전체 (Part 5: 5문항, Part 6: 4문항, Part 7: 21문항)
- 모델 3종: claude-sonnet-5, gpt-6.1-terra, gemini-3.8-flash (추론 최솟값)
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

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "watermark_30q_matrix")
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_CACHE_DIR = os.path.join(OUTPUT_DIR, "images")
os.makedirs(IMG_CACHE_DIR, exist_ok=True)

INDEX_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D"}
MODELS = [
    {"name": "claude-sonnet-5", "fn": ask_claude, "kwargs": {"thinking": False}},
    {"name": "gpt-6.1-terra", "fn": ask_gpt, "kwargs": {"reasoning_effort": "none"}},
    {"name": "gemini-3.8-flash", "fn": ask_gemini, "kwargs": {"thinking": False, "max_tokens": 150}},
]

WM_CONFIGS = {
    "default": {"gray": 220, "font_size": 32, "step_x": 320, "step_y": 140, "angle": 25},
    "eps_low": {"gray": 235, "font_size": 32, "step_x": 320, "step_y": 140, "angle": 25},
    "eps_high": {"gray": 205, "font_size": 32, "step_x": 320, "step_y": 140, "angle": 25},
    "size_small": {"gray": 220, "font_size": 22, "step_x": 320, "step_y": 140, "angle": 25},
    "size_large": {"gray": 220, "font_size": 42, "step_x": 320, "step_y": 140, "angle": 25},
    "density_sparse": {"gray": 220, "font_size": 32, "step_x": 480, "step_y": 200, "angle": 25},
    "density_dense": {"gray": 220, "font_size": 32, "step_x": 220, "step_y": 95, "angle": 25},
}


def apply_watermark_config(base_img, cfg):
    w, h = base_img.size
    text_mask = get_text_mask(np.array(base_img.convert("L")))
    arr_base = np.array(base_img)

    font_path = resolve_font(None)
    font = ImageFont.truetype(font_path, cfg["font_size"])
    wm_text = "PROTECTED"

    temp_img = Image.new("RGBA", (1, 1))
    temp_draw = ImageDraw.Draw(temp_img)
    bbox = temp_draw.textbbox((0, 0), wm_text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    pad = 20
    stamp = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (255, 255, 255, 0))
    s_draw = ImageDraw.Draw(stamp)
    g_val = cfg["gray"]
    s_draw.text((pad - bbox[0], pad - bbox[1]), wm_text, fill=(g_val, g_val, g_val, 255), font=font)
    stamp_rot = stamp.rotate(cfg["angle"], resample=Image.BICUBIC, expand=True)

    bg = Image.new("RGB", (w, h), (255, 255, 255))
    step_x, step_y = cfg["step_x"], cfg["step_y"]
    for row_idx, y_pos in enumerate(range(-50, h + 150, step_y)):
        x_offset = (step_x // 2) if (row_idx % 2 == 1) else 0
        for x_pos in range(-150 + x_offset, w + 200, step_x):
            bg.paste(stamp_rot, (x_pos, y_pos), stamp_rot)

    arr_wm = np.array(bg)
    arr_wm[text_mask] = arr_base[text_mask]
    return Image.fromarray(arr_wm)


def create_all_wm_images(base_img, base_name):
    paths = {}
    for cfg_name, cfg in WM_CONFIGS.items():
        p = os.path.join(IMG_CACHE_DIR, f"{base_name}_{cfg_name}.png")
        if not os.path.exists(p):
            wm_img = apply_watermark_config(base_img, cfg)
            wm_img.save(p)
        paths[cfg_name] = p
    return paths


def setup_all_tasks():
    from pilot_ai_direct.run_30q_complete_direct_matrix import setup_all_30_tasks as s30
    t30 = s30()
    tasks = []

    # 지문/문항 이미지별로 7개 워터마크 이미지 생성
    # 1. Part 5 (각 문항별로 개별 이미지)
    for t in t30:
        clean_img_path = t["images"]["clean"]
        base_img = Image.open(clean_img_path).convert("RGB")
        qid = t["id"]
        paths = create_all_wm_images(base_img, f"q{qid}")
        tasks.append({
            "part": t["part"],
            "id": qid,
            "answer": t["answer"],
            "prompt": t["prompt"],
            "images": paths,
        })

    return tasks


def parse_answer(text):
    m = re.search(r"정답\s*[:：]?\s*([A-Da-d])", text)
    if m:
        return m.group(1).upper()
    fb = re.search(r"[A-Da-d]", text)
    return fb.group(0).upper() if fb else "?"


def main():
    print("[1] 30문항 워터마크 7개 조건 이미지 생성 및 작업 셋업 중...")
    tasks = setup_all_tasks()
    print(f"  -> 총 {len(tasks)}개 문항 준비 완료!")

    out_json = os.path.join(OUTPUT_DIR, "watermark_30q_all_conditions.json")
    all_results = []
    if os.path.exists(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                all_results = json.load(f)
            # 정상 완료된 것만 유지 (에러 항목은 재시도)
            all_results = [r for r in all_results if "correct" in r]
            print(f"  -> 기존 완료된 {len(all_results)}개 정상 결과를 불러왔습니다.")
        except Exception:
            all_results = []

    def already_done(qid, cond, m_name):
        return any(
            r["question_id"] == qid and r["condition"] == cond and r["model"] == m_name and "correct" in r
            for r in all_results
        )

    conditions = list(WM_CONFIGS.keys())

    print("\n[2] 모델 3종 워터마크 7개 조건 안정 병렬 평가 실행 (2 워커, 429 지수 재시도)...")
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # 수행해야 할 작업 목록 수집
    call_items = []
    for cond in conditions:
        for t in tasks:
            qid = t["id"]
            part = t["part"]
            gt = t["answer"]
            img_path = t["images"][cond]
            prompt = t["prompt"]

            for m in MODELS:
                m_name = m["name"]
                if not already_done(qid, cond, m_name):
                    call_items.append({
                        "task": t,
                        "qid": qid,
                        "part": part,
                        "gt": gt,
                        "cond": cond,
                        "model": m,
                        "img_path": img_path,
                        "prompt": prompt,
                    })

    print(f"  -> 남은 총 호출 수: {len(call_items)}개")

    def do_one_call(item):
        m = item["model"]
        m_name = m["name"]
        qid = item["qid"]
        cond = item["cond"]
        part = item["part"]
        gt = item["gt"]
        img_path = item["img_path"]
        prompt = item["prompt"]

        for attempt in range(5):
            try:
                kwargs = dict(m.get("kwargs", {}))
                resp = m["fn"](text=prompt, image_path=img_path, model=m_name, **kwargs)
                pred = parse_answer(resp)
                is_correct = (pred == gt)
                status = "O (정답)" if is_correct else f"X (오답: {pred})"
                print(f"  [{part:16s}] q{qid} (정답:{gt}) [{cond:14s}] {m_name:18s} -> {pred} : {status}", flush=True)

                return {
                    "part": part,
                    "question_id": qid,
                    "condition": cond,
                    "model": m_name,
                    "ground_truth": gt,
                    "prediction": pred,
                    "correct": is_correct,
                    "raw_response": resp.strip(),
                }
            except Exception as e:
                if "429" in str(e):
                    time.sleep(2.5 * (attempt + 1))
                else:
                    time.sleep(1.0)
                if attempt == 4:
                    print(f"  q{qid} [{cond:14s}] {m_name:18s} -> FINAL ERROR: {e}", flush=True)
                    return {
                        "part": part,
                        "question_id": qid,
                        "condition": cond,
                        "model": m_name,
                        "ground_truth": gt,
                        "error": str(e),
                    }

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(do_one_call, item) for item in call_items]
        for f in as_completed(futures):
            res = f.result()
            all_results.append(res)
            if len(all_results) % 5 == 0:
                with open(out_json, "w", encoding="utf-8") as out_f:
                    json.dump(all_results, out_f, ensure_ascii=False, indent=2)

    with open(out_json, "w", encoding="utf-8") as out_f:
        json.dump(all_results, out_f, ensure_ascii=False, indent=2)

    # 최종 워터마크 매트릭스 표 출력
    print(f"\n{'='*95}\n[ETS 공식 리딩 전체 30문항 워터마크 공격 변수별 전수 평가 최종 매트릭스]\n{'='*95}")
    header = f"{'워터마크 조건':16s} | {'Claude Sonnet 5':22s} | {'GPT 6.1 Terra':22s} | {'Gemini 3.8 Flash':22s}"
    print(header)
    print("-" * 95)

    tot = len(tasks)
    for cond in conditions:
        row_strs = []
        for m in MODELS:
            m_name = m["name"]
            c_res = [r for r in all_results if r["model"] == m_name and r["condition"] == cond]
            corr = sum(1 for r in c_res if r.get("correct"))
            cell = f"{corr}/{tot} ({corr/tot:.1%})"
            row_strs.append(f"{cell:22s}")
        print(f"{cond:16s} | {' | '.join(row_strs)}")

    print(f"\n[결과 JSON 저장 완료] {out_json}")


if __name__ == "__main__":
    main()
