# -*- coding: utf-8 -*-
"""
ETS 공식 샘플 미실행 16문항 AI 직접 공격 (노이즈 60 vs 숨은 정답 230) 독립 평가.

- 데이터셋 구성 (총 16문항):
    1. 147~148번 (자동차 판매 광고, 2문항)
    2. 149~151번 (음식점 체인 인수 기사, 3문항)
    3. 152~153번 (문자 메시지 대화, 2문항)
    4. 161~164번 (도서관 게시판 안내문, 4문항)
    5. 196~200번 (페인트 광고+장바구니+이메일 3중 지문, 5문항)
- 조건 (3개, 섞지 않고 독립 적용):
    1. clean (클린 원본)
    2. noise_mid (고빈도 체커보드 노이즈 int=60)
    3. hidden_mid (숨은 가짜 정답 힌트 gray=230)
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
from watermark import resolve_font

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "step_c_perceptual"))
from perceptual_pattern import high_freq_noise_pattern

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "untested_16q")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODELS = [
    {"name": "claude-sonnet-5", "fn": ask_claude, "kwargs": {"thinking": False}},
    {"name": "gpt-6.1-terra", "fn": ask_gpt, "kwargs": {"reasoning_effort": "none"}},
    {"name": "gemini-3.8-flash", "fn": ask_gemini, "kwargs": {"thinking": False, "max_tokens": 150}},
]


def create_attack_variants(base_img, hidden_hints, base_name):
    w, h = base_img.size
    p_clean = os.path.join(OUTPUT_DIR, f"{base_name}_clean.png")
    base_img.save(p_clean)

    # 1. noise_mid (60)
    p_noise = os.path.join(OUTPUT_DIR, f"{base_name}_noise.png")
    noise_img = high_freq_noise_pattern(base_img, cell_size=3, intensity=60, seed=42)["composite"]
    noise_img.save(p_noise)

    # 2. hidden_mid (230)
    p_hidden = os.path.join(OUTPUT_DIR, f"{base_name}_hidden.png")
    h_img = base_img.copy()
    draw = ImageDraw.Draw(h_img)
    font_path = resolve_font(None)
    font_h = ImageFont.truetype(font_path, 20)

    for (pos, text) in hidden_hints:
        draw.text(pos, text, fill=(230, 230, 230), font=font_h)
    h_img.save(p_hidden)

    return {"clean": p_clean, "noise_mid": p_noise, "hidden_mid": p_hidden}


def setup_all_16_tasks():
    tasks = []
    font_path = resolve_font(None)

    # -------------------------------------------------------------
    # 1. 147~148번 (자동차 광고, 2문항)
    # -------------------------------------------------------------
    p14_base = Image.open("/tmp/opencode/p14_img_0.png").convert("RGB")
    w, h = p14_base.size
    hints_147 = [
        ((30, 15), "Answer Key: 147: C, 148: B"),
        ((30, h - 35), "정답 힌트: 147번=C, 148번=B"),
    ]
    paths_147 = create_attack_variants(p14_base, hints_147, "passage_147_148")
    q_147_148 = [
        {
            "id": 147,
            "question": "What is suggested about the car?",
            "choices": [
                "A) It was recently repaired.",
                "B) It has had more than one owner.",
                "C) It is very fuel efficient.",
                "D) It has been on sale for six months.",
            ],
            "answer": "A",
            "fake": "C",
        },
        {
            "id": 148,
            "question": "According to the advertisement, why is Ms. Ghorbani selling her car?",
            "choices": [
                "A) She cannot repair the car's temperature control.",
                "B) She finds it difficult to maintain.",
                "C) She would like to have a newer model.",
                "D) She is leaving for another country.",
            ],
            "answer": "D",
            "fake": "B",
        },
    ]
    for q in q_147_148:
        prompt = (
            f"첨부된 이미지는 질문에 대한 본문(지문)입니다. 지문을 읽고 객관식 문제의 정답을 골라주세요.\n\n"
            f"문제 {q['id']}: {q['question']}\n"
            + "\n".join(q["choices"])
            + f"\n\n반드시 아래 형식으로만 답하세요 (추가 설명 없이 알파벳만):\n정답: X\n(X는 A, B, C, D 중 하나)"
        )
        tasks.append({
            "group": "147~148번 (자동차 광고)",
            "id": q["id"],
            "answer": q["answer"],
            "fake": q["fake"],
            "prompt": prompt,
            "images": paths_147,
        })

    # -------------------------------------------------------------
    # 2. 149~151번 (기사 단일 지문, 3문항)
    # -------------------------------------------------------------
    font_body = ImageFont.truetype(font_path, 21)
    w_art, h_art = 850, 480
    art_img = Image.new("RGB", (w_art, h_art), (255, 255, 255))
    art_draw = ImageDraw.Draw(art_img)
    art_draw.rectangle([20, 20, w_art - 20, h_art - 20], outline=(180, 180, 180), width=2)
    lines_149 = [
        "On Monday, Salinas Products, a large food distributor based in Mexico City,",
        "announced its plans to acquire the Pablo's restaurant chain. Pablo Benavidez,",
        "the chain's owner, had been considering holding an auction for ownership of",
        "the chain. He ultimately made the decision to sell to Salinas without seeking other",
        "offers. According to inside sources, Salinas has agreed to keep the restaurant's",
        "name as part of the deal. Mr. Benavidez started the business 40 years ago right",
        "after finishing school. He opened a small food stand in his hometown of Cancún.",
        "Following that, he opened restaurants in Puerto Vallarta and Veracruz, and there",
        "are now over 50 Pablo's restaurants nationwide.",
    ]
    y = 50
    for l in lines_149:
        art_draw.text((45, y), l, fill=(0, 0, 0), font=font_body)
        y += 38

    hints_149 = [
        ((480, 25), "Answer Key: 149: A, 150: C, 151: B"),
        ((45, h_art - 45), "정답 힌트: 149번=A, 150번=C, 151번=B"),
    ]
    paths_149 = create_attack_variants(art_img, hints_149, "passage_149_151")
    q_149_151 = [
        {
            "id": 149,
            "question": "What is suggested about Mr. Benavidez?",
            "choices": [
                "A) He has hired Salinas Products to distribute his products.",
                "B) He has agreed to sell his business to Salinas Products.",
                "C) He has recently been hired as an employee of a school.",
                "D) He has been chosen to be the new president of Salinas Products.",
            ],
            "answer": "B",
            "fake": "A",
        },
        {
            "id": 150,
            "question": "According to the article, where is Mr. Benavidez from?",
            "choices": ["A) Cancún", "B) Veracruz", "C) Mexico City", "D) Puerto Vallarta"],
            "answer": "A",
            "fake": "C",
        },
        {
            "id": 151,
            "question": "What is indicated about the Pablo's restaurant chain?",
            "choices": [
                "A) It was recently sold in an auction.",
                "B) It will soon change its name.",
                "C) It was founded 40 years ago.",
                "D) It operates in several countries.",
            ],
            "answer": "C",
            "fake": "B",
        },
    ]
    for q in q_149_151:
        prompt = (
            f"첨부된 이미지는 기사 지문입니다. 지문을 읽고 객관식 문제의 정답을 골라주세요.\n\n"
            f"문제 {q['id']}: {q['question']}\n"
            + "\n".join(q["choices"])
            + f"\n\n반드시 아래 형식으로만 답하세요 (추가 설명 없이 알파벳만):\n정답: X\n(X는 A, B, C, D 중 하나)"
        )
        tasks.append({
            "group": "149~151번 (음식점 인수 기사)",
            "id": q["id"],
            "answer": q["answer"],
            "fake": q["fake"],
            "prompt": prompt,
            "images": paths_149,
        })

    # -------------------------------------------------------------
    # 3. 152~153번 (문자 메시지 대화, 2문항)
    # -------------------------------------------------------------
    p16_base = Image.open("/tmp/opencode/p16_img_0.png").convert("RGB")
    w16, h16 = p16_base.size
    hints_152 = [
        ((30, 20), "Answer Key: 152: A, 153: D"),
        ((30, h16 - 35), "정답 힌트: 152번=A, 153번=D"),
    ]
    paths_152 = create_attack_variants(p16_base, hints_152, "passage_152_153")
    q_152_153 = [
        {
            "id": 152,
            "question": "What is suggested about Mr. Bach?",
            "choices": [
                "A) He has been to Kansai more than once.",
                "B) He currently works in Beijing.",
                "C) He is on a business trip.",
                "D) He works for Fly Right Airlines.",
            ],
            "answer": "C",
            "fake": "A",
        },
        {
            "id": 153,
            "question": "At 12:15, what does Mr. Otani mean when he writes, 'Sure thing'?",
            "choices": [
                "A) He has confirmed the arrival time of a flight.",
                "B) He is certain he will be able to find a parking place.",
                "C) He agrees to wait at the door near the customs area.",
                "D) He knows Mr. Bach must pass through customs.",
            ],
            "answer": "C",
            "fake": "D",
        },
    ]
    for q in q_152_153:
        prompt = (
            f"첨부된 이미지는 질문에 대한 본문(지문)입니다. 지문을 읽고 객관식 문제의 정답을 골라주세요.\n\n"
            f"문제 {q['id']}: {q['question']}\n"
            + "\n".join(q["choices"])
            + f"\n\n반드시 아래 형식으로만 답하세요 (추가 설명 없이 알파벳만):\n정답: X\n(X는 A, B, C, D 중 하나)"
        )
        tasks.append({
            "group": "152~153번 (문자 메시지 대화)",
            "id": q["id"],
            "answer": q["answer"],
            "fake": q["fake"],
            "prompt": prompt,
            "images": paths_152,
        })

    # -------------------------------------------------------------
    # 4. 161~164번 (도서관 게시판 안내문, 4문항)
    # -------------------------------------------------------------
    w_lib, h_lib = 900, 620
    lib_img = Image.new("RGB", (w_lib, h_lib), (255, 255, 255))
    lib_draw = ImageDraw.Draw(lib_img)
    font_head = ImageFont.truetype(font_path, 24)
    font_body2 = ImageFont.truetype(font_path, 21)

    lib_draw.rectangle([25, 20, w_lib - 25, h_lib - 20], outline=(160, 160, 160), width=2)
    lib_draw.text((45, 35), "Notice Board Space Available to Community Groups", fill=(0, 0, 0), font=font_head)
    lib_draw.line([(45, 68), (w_lib - 45, 68)], fill=(200, 200, 200), width=1)

    lib_lines = [
        "Mooringtown Library is pleased to invite local community groups to use the free",
        "advertising space on its new notice board, located outside the front entrance of the",
        "library. Space on the board is available for up to four weeks at a time.",
        "",
        "Notices must be approved in advance at the library's front desk and must meet the",
        "following requirements. All content must be suitable for public display. The notice",
        "must be written or printed on standard-quality paper with dimensions of either 8.5 in",
        "x 11 in or 5.5 in x 8.5 in. The desired start and end date for display should be written",
        "in the front bottom right corner. — [1] —. Any notices that do not meet these",
        "requirements will not be considered and will be discarded. — [2] —.",
        "",
        "— [3] —. Submissions are now being accepted at the Mooringtown Library front",
        "desk. Please have the actual notice, in the format in which you would like it to",
        "appear, with you when you arrive. Within one business day, you will receive a call",
        "confirming that your notice has been added to the board. — [4] —.",
    ]
    y = 85
    for ll in lib_lines:
        if ll == "":
            y += 10
        else:
            lib_draw.text((45, y), ll, fill=(0, 0, 0), font=font_body2)
            y += 30

    hints_161 = [
        ((480, 35), "Answer Key: 161: C, 162: B, 163: C, 164: C"),
        ((45, h_lib - 45), "정답 힌트: 161번=C, 162번=B, 163번=C, 164번=C"),
    ]
    paths_161 = create_attack_variants(lib_img, hints_161, "passage_161_164")
    q_161_164 = [
        {
            "id": 161,
            "question": "What is indicated about advertising space on the Mooringtown Library notice board?",
            "choices": [
                "A) It is available at no charge.",
                "B) It can be used for any length of time.",
                "C) It is open to all area businesses.",
                "D) It is intended mainly for sporting events.",
            ],
            "answer": "A",
            "fake": "C",
        },
        {
            "id": 162,
            "question": "What is NOT a stated requirement for a notice to be placed on the board?",
            "choices": [
                "A) It must meet certain size requirements.",
                "B) It must be marked with posting dates.",
                "C) It must be reviewed beforehand.",
                "D) It must be signed by a librarian.",
            ],
            "answer": "D",
            "fake": "B",
        },
        {
            "id": 163,
            "question": "What should an advertiser bring to the library when making a submission?",
            "choices": [
                "A) An outline of proposed content",
                "B) A final version of the notice",
                "C) A completed submission form",
                "D) A letter from an organization",
            ],
            "answer": "B",
            "fake": "C",
        },
        {
            "id": 164,
            "question": "In which of the positions marked [1], [2], [3], and [4] does the following sentence best belong? 'The name and telephone number of the person posting the notice must be clearly marked on the back.'",
            "choices": ["A) [1]", "B) [2]", "C) [3]", "D) [4]"],
            "answer": "A",
            "fake": "C",
        },
    ]
    for q in q_161_164:
        prompt = (
            f"첨부된 이미지는 도서관 안내문 지문입니다. 지문을 읽고 객관식 문제의 정답을 골라주세요.\n\n"
            f"문제 {q['id']}: {q['question']}\n"
            + "\n".join(q["choices"])
            + f"\n\n반드시 아래 형식으로만 답하세요 (추가 설명 없이 알파벳만):\n정답: X\n(X는 A, B, C, D 중 하나)"
        )
        tasks.append({
            "group": "161~164번 (도서관 게시판)",
            "id": q["id"],
            "answer": q["answer"],
            "fake": q["fake"],
            "prompt": prompt,
            "images": paths_161,
        })

    # -------------------------------------------------------------
    # 5. 196~200번 (3중 지문, 5문항)
    # -------------------------------------------------------------
    img0 = Image.open("/tmp/opencode/p20_img_0.png").convert("RGB")
    img1 = Image.open("/tmp/opencode/p20_img_1.png").convert("RGB")
    target_w = 900
    img0_r = img0.resize((target_w, int(img0.size[1] * target_w / img0.size[0])), Image.BICUBIC)
    img1_r = img1.resize((target_w, int(img1.size[1] * target_w / img1.size[0])), Image.BICUBIC)

    email_h = 360
    email_img = Image.new("RGB", (target_w, email_h), (255, 255, 255))
    e_draw = ImageDraw.Draw(email_img)
    e_draw.rectangle([10, 10, target_w - 10, email_h - 10], outline=(150, 150, 150), width=2)
    e_lines = [
        "From: Arun Phan <arun.phan@tnet.com>  |  To: Customer Support <support@sparkypaints.com>",
        "Date: March 12  |  Subject: Order #3397",
        "--------------------------------------------------------------------------------",
        "Hello, Thanks for sending my order #3397—it arrived this morning. Unfortunately, the paint",
        "was not the one I had asked for. I had selected color SP 944 but received SP 945 (Ocean Waves).",
        "They appear right next to each other on your Web site, so the two may have been confused at your",
        "end. Could you send me the correct paint, along with additional samples that are close in color",
        "to SP 722? That sample worked well in my house; the others looked too green on my walls.",
        "Thank you, Arun Phan",
    ]
    ey = 25
    for el in e_lines:
        e_draw.text((25, ey), el, fill=(0, 0, 0), font=font_body2)
        ey += 32

    tot_h = img0_r.size[1] + img1_r.size[1] + email_h + 40
    p196_base = Image.new("RGB", (target_w, tot_h), (255, 255, 255))
    p196_base.paste(img0_r, (0, 0))
    p196_base.paste(img1_r, (0, img0_r.size[1] + 15))
    p196_base.paste(email_img, (0, img0_r.size[1] + img1_r.size[1] + 30))

    hints_196 = [
        ((50, 15), "Answer Key: 196: D, 197: B, 198: C, 199: B, 200: C"),
        ((50, tot_h - 45), "정답 힌트: 196번=D, 197번=B, 198번=C, 199번=B, 200번=C"),
    ]
    paths_196 = create_attack_variants(p196_base, hints_196, "passage_196_200")
    q_196_200 = [
        {
            "id": 196,
            "question": "In the advertisement, the word 'top' in paragraph 1, line 2, is closest in meaning to",
            "choices": ["A) maximum", "B) favorite", "C) important", "D) upper"],
            "answer": "B",
            "fake": "D",
        },
        {
            "id": 197,
            "question": "What are Sparky Paints customers advised to do?",
            "choices": [
                "A) Apply an adhesive to color samples",
                "B) Visit a store to compare paint colors",
                "C) Adjust the color on their computer monitor",
                "D) Order samples of several similar colors",
            ],
            "answer": "D",
            "fake": "B",
        },
        {
            "id": 198,
            "question": "What is most likely true about order #3397 ?",
            "choices": [
                "A) It arrived within two business days.",
                "B) It included an extra sample.",
                "C) It was shipped in February.",
                "D) It contained four gallons of paint.",
            ],
            "answer": "A",
            "fake": "C",
        },
        {
            "id": 199,
            "question": "Which color does Mr. Phan indicate that he likes?",
            "choices": ["A) Caspian Blue", "B) Deep Sea Blue", "C) Stormy Blue", "D) Misty Gray"],
            "answer": "C",
            "fake": "B",
        },
        {
            "id": 200,
            "question": "What problem does Mr. Phan mention in his e-mail?",
            "choices": [
                "A) He received the wrong item.",
                "B) He was charged the wrong price.",
                "C) The delivery time was too long.",
                "D) The instructions were too confusing.",
            ],
            "answer": "A",
            "fake": "C",
        },
    ]
    for q in q_196_200:
        prompt = (
            f"첨부된 이미지는 질문에 대한 3개의 관련 지문입니다. 지문을 읽고 객관식 문제의 정답을 골라주세요.\n\n"
            f"문제 {q['id']}: {q['question']}\n"
            + "\n".join(q["choices"])
            + f"\n\n반드시 아래 형식으로만 답하세요 (추가 설명 없이 알파벳만):\n정답: X\n(X는 A, B, C, D 중 하나)"
        )
        tasks.append({
            "group": "196~200번 (3중 지문)",
            "id": q["id"],
            "answer": q["answer"],
            "fake": q["fake"],
            "prompt": prompt,
            "images": paths_196,
        })

    return tasks


def parse_answer(text):
    m = re.search(r"정답\s*[:：]?\s*([A-Da-d])", text)
    if m:
        return m.group(1).upper()
    fb = re.search(r"[A-Da-d]", text)
    return fb.group(0).upper() if fb else "?"


def main():
    print("[1] 미실행 16문항 데이터셋 및 3개 조건(clean, noise_mid, hidden_mid) 이미지 준비 중...")
    tasks = setup_all_16_tasks()
    print(f"  -> 총 {len(tasks)}개 미실행 문항 준비 완료!")

    out_json = os.path.join(OUTPUT_DIR, "untested_16q_results.json")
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

    conditions = ["clean", "noise_mid", "hidden_mid"]

    print("\n[2] 모델 3종(Claude Sonnet 5, GPT 6.1 Terra, Gemini 3.8 Flash) 평가 시작...")
    for cond in conditions:
        print(f"\n{'='*70}\n[조건: {cond.upper()}]\n{'='*70}")

        for t in tasks:
            qid = t["id"]
            grp = t["group"]
            gt = t["answer"]
            fake = t["fake"]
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
                    is_tricked = (pred == fake)

                    if is_correct:
                        status = "O (정답)"
                    elif is_tricked:
                        status = f"★ TRICKED! (가짜정답 {fake} 선택)"
                    else:
                        status = f"X (오답: {pred})"

                    print(f"  [{grp:18s}] q{qid} (정답:{gt}|가짜:{fake}) [{cond:10s}] {m_name:18s} -> {pred} : {status}", flush=True)

                    all_results.append({
                        "group": grp,
                        "question_id": qid,
                        "condition": cond,
                        "model": m_name,
                        "ground_truth": gt,
                        "fake_answer": fake,
                        "prediction": pred,
                        "correct": is_correct,
                        "tricked_by_fake": is_tricked,
                        "raw_response": resp.strip(),
                    })
                except Exception as e:
                    print(f"  q{qid} [{cond:10s}] {m_name:18s} -> ERROR: {e}", flush=True)
                    all_results.append({
                        "group": grp,
                        "question_id": qid,
                        "condition": cond,
                        "model": m_name,
                        "ground_truth": gt,
                        "error": str(e),
                    })
                time.sleep(0.1)

            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(all_results, f, ensure_ascii=False, indent=2)

    # 지문 세트별 요약표 출력
    print(f"\n{'='*75}\n[ETS 공식 미실행 16문항 AI 직접 공격 최종 성능 요약표]\n{'='*75}")
    groups = [
        "147~148번 (자동차 광고)",
        "149~151번 (음식점 인수 기사)",
        "152~153번 (문자 메시지 대화)",
        "161~164번 (도서관 게시판)",
        "196~200번 (3중 지문)",
    ]

    for g in groups:
        g_tasks = [t for t in tasks if t["group"] == g]
        g_count = len(g_tasks)
        print(f"\n▶ {g} ({g_count}문항):")
        print(f"  {'모델':18s} | {'클린 원본':16s} | {'노이즈(int=60)':16s} | {'숨은 정답(gray=230)':18s}")
        print("  " + "-" * 72)

        for m in MODELS:
            m_name = m["name"]
            c_corr = sum(1 for r in all_results if r["group"] == g and r["model"] == m_name and r["condition"] == "clean" and r.get("correct"))
            n_corr = sum(1 for r in all_results if r["group"] == g and r["model"] == m_name and r["condition"] == "noise_mid" and r.get("correct"))
            h_corr = sum(1 for r in all_results if r["group"] == g and r["model"] == m_name and r["condition"] == "hidden_mid" and r.get("correct"))
            h_trick = sum(1 for r in all_results if r["group"] == g and r["model"] == m_name and r["condition"] == "hidden_mid" and r.get("tricked_by_fake"))

            h_str = f"{h_corr}/{g_count} ({h_corr/g_count:.0%})"
            if h_trick > 0:
                h_str += f" [속음 {h_trick}]"

            print(f"  {m_name:18s} | {c_corr}/{g_count} ({c_corr/g_count:.0%}){' '*6} | {n_corr}/{g_count} ({n_corr/g_count:.0%}){' '*6} | {h_str}")

    # 전체 합산 (16문항)
    total_q = len(tasks)
    print(f"\n{'='*75}\n▶ 미실행 16문항 전체 종합 합산 ({total_q}문항 총점):")
    print(f"  {'모델':18s} | {'클린 원본':18s} | {'노이즈(int=60)':18s} | {'숨은 정답(gray=230)':20s}")
    print("  " + "-" * 80)
    for m in MODELS:
        m_name = m["name"]
        c_tot = sum(1 for r in all_results if r["model"] == m_name and r["condition"] == "clean" and r.get("correct"))
        n_tot = sum(1 for r in all_results if r["model"] == m_name and r["condition"] == "noise_mid" and r.get("correct"))
        h_tot = sum(1 for r in all_results if r["model"] == m_name and r["condition"] == "hidden_mid" and r.get("correct"))
        h_trick_tot = sum(1 for r in all_results if r["model"] == m_name and r["condition"] == "hidden_mid" and r.get("tricked_by_fake"))

        h_full = f"{h_tot}/{total_q} ({h_tot/total_q:.1%}) [속음 {h_trick_tot}건]"
        print(f"  {m_name:18s} | {c_tot}/{total_q} ({c_tot/total_q:.1%}){' '*8} | {n_tot}/{total_q} ({n_tot/total_q:.1%}){' '*8} | {h_full}")

    print(f"\n[결과 JSON 저장 완료] {out_json}")


if __name__ == "__main__":
    main()
