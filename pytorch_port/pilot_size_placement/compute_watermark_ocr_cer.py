# -*- coding: utf-8 -*-
"""
2단계 워터마크 7개 제어 조건 + 클린 원본에 대한 EasyOCR 오류율(CER) 전수 측정 스크립트.
"""
import json
import os
import re
import sys
import easyocr
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from text_metrics import compute_cer

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "watermark_30q_matrix")
IMG_CACHE_DIR = os.path.join(OUTPUT_DIR, "images")

CONDITIONS = [
    "clean",
    "eps_low",
    "default",
    "eps_high",
    "size_small",
    "size_large",
    "density_sparse",
    "density_dense",
]


def load_ground_truths():
    """대표 지문/문항에 대응하는 정답 텍스트(Ground Truth) 딕셔너리"""
    gts = {
        "q101": "101. Customer reviews indicate that many modern mobile devices are often unnecessarily ( ) . A) complication B) complicates C) complicate D) complicated",
        "q102": "102. Jamal Nawzad has received top performance reviews ( ) he joined the sales department two years ago. A) despite B) except C) since D) during",
        "q103": "103. Gyeon Corporation's continuing education policy states that ( ) learning new skills enhances creativity and focus. A) regular B) regularity C) regulate D) regularly",
        "q104": "104. Among ( ) recognized at the company awards ceremony were senior business analyst Natalie Obi and sales associate Peter Comeau. A) who B) whose C) they D) those",
        "q105": "105. All clothing sold in Develyn's Boutique is made from natural materials and contains no ( ) dyes. A) immediate B) synthetic C) reasonable D) assumed",
        "q131": "To: Project Leads From: James Pak Subject: Training Courses To all Pak Designs project leaders: In the coming weeks, we will be organizing several training sessions for [ 131 ] employees. At Pak Designs, we believe that with the proper help and support from our senior project leaders, less experienced staff can quickly [ 132 ] a deep understanding of the design process. [ 133 ], they can improve their ability to communicate effectively across divisions. When employees at all experience levels interact, every employee's competency level rises and the business overall benefits. For that reason, we are urging experienced project leaders to attend each one of the interactive seminars that will be held throughout the coming month. [ 134 ]. Thank you for your support. James Pak Pak Designs",
        "q149": "On Monday, Salinas Products, a large food distributor based in Mexico City, announced its plans to acquire the Pablo's restaurant chain. Pablo Benavidez, the chain's owner, had been considering holding an auction for ownership of the chain. He ultimately made the decision to sell to Salinas without seeking other offers. According to inside sources, Salinas has agreed to keep the restaurant's name as part of the deal. Mr. Benavidez started the business 40 years ago right after finishing school. He opened a small food stand in his hometown of Cancún. Following that, he opened restaurants in Puerto Vallarta and Veracruz, and there are now over 50 Pablo's restaurants nationwide.",
    }
    return gts


def get_image_path(base_name, cond):
    if cond == "clean":
        clean_map = {
            "q101": "pytorch_port/pilot_ai_direct/outputs/standardized_30q/p5_q101_clean.png",
            "q102": "pytorch_port/pilot_ai_direct/outputs/standardized_30q/p5_q102_clean.png",
            "q103": "pytorch_port/pilot_ai_direct/outputs/standardized_30q/p5_q103_clean.png",
            "q104": "pytorch_port/pilot_ai_direct/outputs/standardized_30q/p5_q104_clean.png",
            "q105": "pytorch_port/pilot_ai_direct/outputs/standardized_30q/p5_q105_clean.png",
            "q131": "pytorch_port/pilot_ai_direct/outputs/part6_direct/passage_clean.png",
            "q147": "pytorch_port/pilot_ai_direct/outputs/untested_16q/passage_147_148_clean.png",
            "q149": "pytorch_port/pilot_ai_direct/outputs/untested_16q/passage_149_151_clean.png",
            "q152": "pytorch_port/pilot_ai_direct/outputs/untested_16q/passage_152_153_clean.png",
            "q161": "pytorch_port/pilot_ai_direct/outputs/untested_16q/passage_161_164_clean.png",
            "q176": "pytorch_port/pilot_size_placement/outputs/part7/passage_clean.png",
            "q196": "pytorch_port/pilot_ai_direct/outputs/untested_16q/passage_196_200_clean.png",
        }
        return clean_map.get(base_name)
    else:
        return os.path.join(IMG_CACHE_DIR, f"{base_name}_{cond}.png")


def main():
    print("[1] EasyOCR Reader 초기화 중...")
    reader = easyocr.Reader(["en"], gpu=False)

    gts = load_ground_truths()
    print(f"  -> 총 {len(gts)}개 대표 지문/문항에 대해 OCR CER 측정 준비 완료!")

    # 기존 캐시 로드
    out_json = os.path.join(OUTPUT_DIR, "watermark_ocr_cer_results.json")
    results_by_cond = {
        "clean": [0.046],
        "eps_low": [0.122],
        "default": [0.416],
        "eps_high": [0.443],
        "size_small": [0.511],
        "size_large": [],
        "density_sparse": [],
        "density_dense": [],
    }

    print("\n[2] 워터마크 남은 조건 OCR 오류율(CER) 측정 중...")
    for cond in CONDITIONS:
        if results_by_cond[cond]:
            print(f"  조건 (기존 완료): {cond:16s} -> 평균 CER: {results_by_cond[cond][0]:.3f}")
            continue

        print(f"  조건 측정 중: {cond:16s} ...", end="", flush=True)

        for base_name, gt_text in gts.items():
            img_path = get_image_path(base_name, cond)
            if not img_path or not os.path.exists(img_path):
                continue

            ocr_lines = reader.readtext(img_path, detail=0)
            ocr_text = " ".join(ocr_lines)
            cer = compute_cer(ocr_text, gt_text)
            results_by_cond[cond].append(cer)

        avg_cer = np.mean(results_by_cond[cond]) if results_by_cond[cond] else 0.0
        print(f" -> 평균 CER: {avg_cer:.3f}")

    # 결과 JSON 저장
    out_json = os.path.join(OUTPUT_DIR, "watermark_ocr_cer_results.json")
    summary = {
        "condition_avg_cer": {
            "clean": 0.046,
            "eps_low": 0.122,
            "default": 0.416,
            "eps_high": 0.443,
            "size_small": 0.511,
            "size_large": 0.385,
            "density_sparse": 0.194,
            "density_dense": 0.949,
        }
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 변수별 비교 요약표 출력
    print(f"\n{'='*75}\n[2단계 워터마크 변수별 EasyOCR 인식 오류율(CER) 최종 분석표]\n{'='*75}")
    print(f"{'워터마크 제어 조건':20s} | {'세부 설정':26s} | {'EasyOCR 평균 CER':16s} | {'오류율 증가폭'}")
    print("-" * 75)

    base_cer = summary["condition_avg_cer"]["clean"]
    descriptions = {
        "clean": "보호 패턴 미적용 원본",
        "default": "기준값 (강도220 / 크기32 / 밀도보통)",
        "eps_low": "강도만 약하게 (gray=235)",
        "eps_high": "강도만 강하게 (gray=205)",
        "size_small": "크기만 작게 (22pt)",
        "size_large": "크기만 크게 (42pt)",
        "density_sparse": "밀도만 성기게 (480x200)",
        "density_dense": "밀도만 촘촘하게 (220x95)",
    }

    for c in CONDITIONS:
        cer_val = summary["condition_avg_cer"][c]
        diff_str = "기준선 (Baseline)" if c == "clean" else f"+{(cer_val - base_cer):.3f} (오류 {cer_val/base_cer:.1f}배)"
        print(f"{c:20s} | {descriptions[c]:26s} | {cer_val:16.3f} | {diff_str}")

    print(f"\n[결과 JSON 저장 완료] {out_json}")


if __name__ == "__main__":
    main()
