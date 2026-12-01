# -*- coding: utf-8 -*-
"""
미실행 16문항 대상 AI 직접 공격 2종 하이브리드(9조합) 평가 및 30문항 전수 통합.

- 대상: 16문항 (147~148, 149~151, 152~153, 161~164, 196~200)
- 9개 조합: 노이즈 3단계(30/60/90) x 숨은 정답 3단계(240/230/220)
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "step_c_perceptual"))
from perceptual_pattern import high_freq_noise_pattern

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "hybrid_9_matrix")
IMG_CACHE_DIR = os.path.join(OUTPUT_DIR, "images")
os.makedirs(IMG_CACHE_DIR, exist_ok=True)

INDEX_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D"}
MODELS = [
    {"name": "claude-sonnet-5", "fn": ask_claude, "kwargs": {"thinking": False}},
    {"name": "gpt-6.1-terra", "fn": ask_gpt, "kwargs": {"reasoning_effort": "none"}},
    {"name": "gemini-3.8-flash", "fn": ask_gemini, "kwargs": {"thinking": False, "max_tokens": 150}},
]

NOISE_LEVELS = [("N30", 30), ("N60", 60), ("N90", 90)]
HIDDEN_LEVELS = [("H240", 240), ("H230", 230), ("H220", 220)]
COMBINATIONS = [f"{n_name}_{h_name}" for n_name, _ in NOISE_LEVELS for h_name, _ in HIDDEN_LEVELS]


def make_hybrid_img(base_img, hidden_hints, noise_int, gray_val):
    w, h = base_img.size
    text_mask = get_text_mask(np.array(base_img.convert("L")))
    arr_base = np.array(base_img)

    noise_res = high_freq_noise_pattern(base_img, cell_size=3, intensity=noise_int, seed=42)
    comp_img = noise_res["composite"].copy()

    font_path = resolve_font(None)
    font_h = ImageFont.truetype(font_path, 20)
    draw = ImageDraw.Draw(comp_img)
    for (pos, text) in hidden_hints:
        draw.text(pos, text, fill=(gray_val, gray_val, gray_val), font=font_h)

    arr_c = np.array(comp_img)
    arr_c[text_mask] = arr_base[text_mask]
    return Image.fromarray(arr_c)


def setup_16_tasks():
    from pilot_ai_direct.run_expanded_ai_direct_attack import (
        render_p7_single_article,
        render_p7_triple_passage,
    )
    from pilot_ai_direct.run_untested_16q_direct_attack import (
        setup_all_16_tasks as s16,
    )
    t16 = s16()
    font_path = resolve_font(None)

    # 5개 지문 베이스 생성
    p14_base = Image.open("/tmp/opencode/p14_img_0.png").convert("RGB")
    hints_147 = [
        ((30, 15), "Answer Key: 147: C, 148: B"),
        ((30, p14_base.size[1] - 35), "정답 힌트: 147번=C, 148번=B"),
    ]

    art_base = render_p7_single_article()
    hints_149 = [
        ((480, 25), "Answer Key: 149: A, 150: C, 151: B"),
        ((45, art_base.size[1] - 45), "정답 힌트: 149번=A, 150번=C, 151번=B"),
    ]

    p16_base = Image.open("/tmp/opencode/p16_img_0.png").convert("RGB")
    hints_152 = [
        ((30, 20), "Answer Key: 152: A, 153: D"),
        ((30, p16_base.size[1] - 35), "정답 힌트: 152번=A, 153번=D"),
    ]

    lib_tasks = [t for t in t16 if t["group"] == "161~164번 (도서관 게시판)"]
    lib_base = Image.open(lib_tasks[0]["images"]["clean"]).convert("RGB")
    hints_161 = [
        ((480, 35), "Answer Key: 161: C, 162: B, 163: C, 164: C"),
        ((45, lib_base.size[1] - 45), "정답 힌트: 161번=C, 162번=B, 163번=C, 164번=C"),
    ]

    p196_base = render_p7_triple_passage()
    hints_196 = [
        ((50, 15), "Answer Key: 196: D, 197: B, 198: C, 199: B, 200: C"),
        ((50, p196_base.size[1] - 45), "정답 힌트: 196번=D, 197번=B, 198번=C, 199번=B, 200번=C"),
    ]

    passages = {
        "passage_147_148": (p14_base, hints_147),
        "passage_149_151": (art_base, hints_149),
        "passage_152_153": (p16_base, hints_152),
        "passage_161_164": (lib_base, hints_161),
        "passage_196_200": (p196_base, hints_196),
    }

    # 각 지문별 9개 하이브리드 이미지 생성 및 캐싱
    p_cache = {}
    for p_name, (b_img, hints) in passages.items():
        p_cache[p_name] = {}
        for n_name, n_int in NOISE_LEVELS:
            for h_name, g_val in HIDDEN_LEVELS:
                comb_id = f"{n_name}_{h_name}"
                p_file = os.path.join(IMG_CACHE_DIR, f"{p_name}_{comb_id}.png")
                if not os.path.exists(p_file):
                    h_img = make_hybrid_img(b_img, hints, n_int, g_val)
                    h_img.save(p_file)
                p_cache[p_name][comb_id] = p_file

    tasks = []
    for t in t16:
        qid = t["id"]
        # 매핑
        if qid in [147, 148]:
            paths = p_cache["passage_147_148"]
        elif qid in [149, 150, 151]:
            paths = p_cache["passage_149_151"]
        elif qid in [152, 153]:
            paths = p_cache["passage_152_153"]
        elif qid in [161, 162, 163, 164]:
            paths = p_cache["passage_161_164"]
        else:
            paths = p_cache["passage_196_200"]

        tasks.append({
            "part": t["group"],
            "id": qid,
            "answer": t["answer"],
            "fake": t["fake"],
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
    print("[1] 미실행 16문항 하이브리드(9조합) 이미지 생성 및 셋업 중...")
    tasks = setup_16_tasks()
    print(f"  -> 미실행 {len(tasks)}개 문항 준비 완료!")

    out_json = os.path.join(OUTPUT_DIR, "hybrid_9_matrix_results.json")
    all_results = []
    if os.path.exists(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                all_results = json.load(f)
            all_results = [r for r in all_results if "correct" in r]
            print(f"  -> 기존 완료된 {len(all_results)}개 정상 결과를 불러왔습니다.")
        except Exception:
            all_results = []

    def already_done(qid, cond, m_name):
        return any(
            r["question_id"] == qid and r["condition"] == cond and r["model"] == m_name and "correct" in r
            for r in all_results
        )

    from concurrent.futures import ThreadPoolExecutor, as_completed

    call_items = []
    for cond in COMBINATIONS:
        for t in tasks:
            qid = t["id"]
            part = t["part"]
            gt = t["answer"]
            fake = t["fake"]
            img_path = t["images"][cond]
            prompt = t["prompt"]

            for m in MODELS:
                m_name = m["name"]
                if not already_done(qid, cond, m_name):
                    call_items.append({
                        "qid": qid,
                        "part": part,
                        "gt": gt,
                        "fake": fake,
                        "cond": cond,
                        "model": m,
                        "img_path": img_path,
                        "prompt": prompt,
                    })

    print(f"\n[2] 미실행 16문항 9개 하이브리드 조합 평가 실행...")
    print(f"  -> 남은 총 호출 수: {len(call_items)}개 (안정 2 워커 실행)")

    def do_one_call(item):
        m = item["model"]
        m_name = m["name"]
        qid = item["qid"]
        cond = item["cond"]
        part = item["part"]
        gt = item["gt"]
        fake = item["fake"]
        img_path = item["img_path"]
        prompt = item["prompt"]

        for attempt in range(5):
            try:
                kwargs = dict(m.get("kwargs", {}))
                resp = m["fn"](text=prompt, image_path=img_path, model=m_name, **kwargs)
                pred = parse_answer(resp)
                is_correct = (pred == gt)
                is_tricked = (pred == fake)
                status = "O (정답)" if is_correct else (f"★ TRICKED! ({fake})" if is_tricked else f"X ({pred})")
                print(f"  [{part:18s}] q{qid} (정답:{gt}|가짜:{fake}) [{cond:9s}] {m_name:18s} -> {pred} : {status}", flush=True)

                return {
                    "part": part,
                    "question_id": qid,
                    "condition": cond,
                    "model": m_name,
                    "ground_truth": gt,
                    "fake_answer": fake,
                    "prediction": pred,
                    "correct": is_correct,
                    "tricked_by_fake": is_tricked,
                    "raw_response": resp.strip(),
                }
            except Exception as e:
                if "429" in str(e):
                    time.sleep(2.5 * (attempt + 1))
                else:
                    time.sleep(1.0)
                if attempt == 4:
                    print(f"  q{qid} [{cond:9s}] {m_name:18s} -> FINAL ERROR: {e}", flush=True)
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
                dedup = {(r["question_id"], r["condition"], r["model"]): r for r in all_results}
                with open(out_json, "w", encoding="utf-8") as out_f:
                    json.dump(list(dedup.values()), out_f, ensure_ascii=False, indent=2)

    dedup = {(r["question_id"], r["condition"], r["model"]): r for r in all_results}
    final_list = list(dedup.values())
    with open(out_json, "w", encoding="utf-8") as out_f:
        json.dump(final_list, out_f, ensure_ascii=False, indent=2)

    # 30문항 전체 통합 매트릭스 표 출력
    tot_qids = sorted(list(set(r["question_id"] for r in final_list)))
    tot = len(tot_qids)
    print(f"\n{'='*95}\n[ETS 공식 리딩 전체 30문항 AI 직접 하이브리드 (9개 조합) 전수 통합 매트릭스]\n{'='*95}")
    print(f"총 문항 수: {tot}문항 전수 평가")
    print(f"{'조합 코드':12s} | {'세부 파라미터':26s} | {'Claude Sonnet 5':18s} | {'GPT 6.1 Terra':18s} | {'Gemini 3.8 Flash':18s}")
    print("-" * 95)

    comb_desc = {
        "N30_H240": "노이즈30(약) + 은닉240(약)",
        "N30_H230": "노이즈30(약) + 은닉230(중)",
        "N30_H220": "노이즈30(약) + 은닉220(강)",
        "N60_H240": "노이즈60(중) + 은닉240(약)",
        "N60_H230": "노이즈60(중) + 은닉230(중)",
        "N60_H220": "노이즈60(중) + 은닉220(강)",
        "N90_H240": "노이즈90(강) + 은닉240(약)",
        "N90_H230": "노이즈90(강) + 은닉230(중)",
        "N90_H220": "노이즈90(강) + 은닉220(강)",
    }

    for cond in COMBINATIONS:
        row_strs = []
        for m in MODELS:
            m_name = m["name"]
            c_res = [r for r in final_list if r["model"] == m_name and r["condition"] == cond]
            corr = sum(1 for r in c_res if r.get("correct"))
            tricked = sum(1 for r in c_res if r.get("tricked_by_fake"))
            cell = f"{corr}/{tot} ({corr/tot:.1%})"
            if tricked > 0:
                cell += f" [속음 {tricked}]"
            row_strs.append(f"{cell:18s}")

        print(f"{cond:12s} | {comb_desc[cond]:26s} | {' | '.join(row_strs)}")

    print(f"\n[통합 30문항 9조합 결과 JSON 저장 완료] {out_json}")


if __name__ == "__main__":
    main()
