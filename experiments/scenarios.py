"""Authored, parallel EN/KO service scenarios. No actual customer records.

The prompt is a user message. Append suffix as the assistant prefix with no
trailing space. Score each *bare* digit in the given candidate order.
"""
from collections import Counter
from itertools import product
from random import Random


NAMES = {
    "en": ("Mina", "Jisu", "Junho", "Sora", "Hana", "Taehyun", "Yujin", "Seojun"),
    "ko": ("민아", "지수", "준호", "소라", "하나", "태현", "유진", "서준"),
}
DIGITS = tuple("12345678")
SUFFIX = {"en": "Answer:", "ko": "답:"}
FRAMES = ("handover", "log", "request")
# Each frame has a setting, a record per person, a decision per request,
# an alternative final-value sentence for the explicit control, and a query.
TEMPLATES = {
    ("booking", "en"): (
        ("I'm setting the tables for tonight. If a change was turned down, the original party size still stands.",
         "{name} booked for {old} and asked to change it to {new}.",
         "The change for {name} was {status}.",
         "The final party size for {name} is {final}.",
         "How many places should I set for {name}?"),
        ("Dinner reservation log. Apply only approved changes to party sizes.",
         "{name} — booked for {old}, requested {new}.",
         "{name}'s change request — {status}.",
         "{name}'s confirmed headcount — {final}.",
         "How many guests are on the final booking for {name}?"),
        ("Can you check the guest list for me? We keep the original headcount unless the adjustment goes through.",
         "I have a table for {old} under {name}, with a request for {new} instead.",
         "The restaurant {status} the adjustment for {name}.",
         "The restaurant confirmed a table for {final} under {name}.",
         "What number should I put down for {name}'s party?"),
    ),
    ("booking", "ko"): (
        ("오늘 저녁 테이블을 준비 중이에요. 변경이 거절되면 원래 예약 인원 그대로예요.",
         "{name} 님은 원래 {old}명으로 예약했다가 {new}명으로 바꿔 달라고 하셨어요.",
         "{name} 님의 인원 변경은 {status}.",
         "{name} 님의 최종 예약 인원은 {final}명이에요.",
         "{name} 님 테이블에 몇 명분을 준비하면 될까요?"),
        ("저녁 예약 장부입니다. 승인된 인원 변경만 반영하세요.",
         "{name} 님 — 기존 예약 {old}명, 변경 희망 {new}명.",
         "{name} 님 인원 변경 요청 — {status}.",
         "{name} 님 최종 예약 인원 — {final}명.",
         "{name} 님의 최종 예약은 몇 명인가요?"),
        ("예약 명단을 확인해 주세요. 인원 조정이 받아들여지지 않으면 기존 인원을 유지해요.",
         "{name} 님 이름으로 {old}명이 예약돼 있는데 {new}명으로 조정해 달라는 연락이 왔어요.",
         "식당에서 {name} 님의 인원 조정을 {status}.",
         "식당에서 {name} 님 일행을 {final}명으로 확정했어요.",
         "{name} 님 일행은 몇 명으로 적으면 될까요?"),
    ),
    ("shipping", "en"): (
        ("I'm sorting parcels for the office tower. If a floor change was turned down, the original delivery floor still stands.",
         "{name}'s parcel was going to floor {old}. They asked for floor {new} instead.",
         "The change for {name} was {status}.",
         "The final delivery floor for {name} is {final}.",
         "Which floor should I take {name}'s parcel to?"),
        ("Office delivery log. Apply only approved changes to delivery floors.",
         "{name} — original floor {old}, requested floor {new}.",
         "{name}'s change request — {status}.",
         "{name}'s confirmed delivery floor — {final}.",
         "Which floor is listed for {name} after processing the requests?"),
        ("Can you check the driver's route for me? Use the original floor unless the adjustment goes through.",
         "I have a delivery to floor {old} for {name}, with a request for floor {new} instead.",
         "The dispatcher {status} the adjustment for {name}.",
         "The dispatcher confirmed floor {final} for {name}.",
         "Which floor should I put down for {name}'s delivery?"),
    ),
    ("shipping", "ko"): (
        ("사무실 건물에 배달할 택배를 분류 중이에요. 층 변경이 거절되면 원래 배송 층 그대로예요.",
         "{name} 님 택배는 원래 {old}층으로 갈 예정이었는데 {new}층으로 바꿔 달라고 하셨어요.",
         "{name} 님의 배송 층 변경은 {status}.",
         "{name} 님의 최종 배송지는 {final}층이에요.",
         "{name} 님 택배는 몇 층으로 가져가면 될까요?"),
        ("사무실 배송 기록입니다. 승인된 배송 층 변경만 반영하세요.",
         "{name} 님 — 기존 배송지 {old}층, 변경 희망 {new}층.",
         "{name} 님 배송 층 변경 요청 — {status}.",
         "{name} 님 최종 배송지 — {final}층.",
         "요청 처리 후 {name} 님의 배송지는 몇 층인가요?"),
        ("기사님 배송 일정을 확인해 주세요. 층 조정이 받아들여지지 않으면 기존 층으로 배달해요.",
         "{name} 님께 {old}층으로 배달하기로 했는데 {new}층으로 조정해 달라는 연락이 왔어요.",
         "배차 담당자가 {name} 님의 배송 층 조정을 {status}.",
         "배차 담당자가 {name} 님의 배송지를 {final}층으로 확정했어요.",
         "{name} 님 배송지는 몇 층으로 적으면 될까요?"),
    ),
}
STATUS = {
    "en": (("declined", "approved"), ("denied", "approved"), ("rejected", "accepted")),
    "ko": (("거절됐어요", "승인됐어요"), ("거절", "승인"), ("거절했어요", "승인했어요")),
}
INSTRUCTION = {"en": "Reply with just the number.", "ko": "숫자만 답해 주세요."}


def _block(index):
    """Balance values by role and direction of change within eight histories."""
    rng = Random(20261216 + index)
    while True:
        digits = rng.sample(DIGITS, 8)
        offset = rng.sample(range(8), 4)
        values = [tuple(digits[(i + j) % 8] for j in offset) for i in range(8)]
        directions = Counter((a < b, c < d) for a, b, c, d in values)
        if len(directions) == 4 and max(directions.values()) == 2:
            break
    names = rng.sample(range(8), 8)
    # Each name occurs once per role in every block; the cyclic offset varies.
    return [(names[i], names[(i + 1 + index % 7) % 8], row)
            for i, row in enumerate(values)]


def scenarios(domain, lang, n=48, *, mode="base"):
    """Yield metadata, user prompt, assistant prefix, and four semantic candidates.

    a/b are first/second request decisions (1 = approved). The changed
    decision order is encoded by the index of the person mentioned first.
    The focus condition preserves two deliberately identical off-target views.
    """
    if (domain, lang) not in TEMPLATES or mode not in ("base", "focus", "explicit"):
        raise ValueError((domain, lang, mode))
    if n <= 0:
        raise ValueError(n)
    for story in range(n):
        block, slot = divmod(story, 8)
        if not slot:
            group = _block(block)
        x, y, vals = group[slot]
        names = NAMES[lang][x], NAMES[lang][y]
        frame, order = (block // 2) % 3, block % 2
        intro, record, decision, explicit, ask = TEMPLATES[domain, lang][frame]
        for a, b, q in product((0, 1), repeat=3):
            bits = (a, b)
            args = [dict(name=names[i], old=vals[2*i], new=vals[2*i+1],
                         status=STATUS[lang][frame][bits[i]], final=vals[2*i+bits[i]])
                    for i in (0, 1)]
            visible = (q,) if mode == "focus" else (0, 1)
            verdicts = (q,) if mode == "focus" else (order, 1-order)
            template = explicit if mode == "explicit" else decision
            lines = [intro] + [record.format(**args[i]) for i in visible]
            lines.extend(template.format(**args[i]) for i in verdicts)
            lines.append(ask.format(name=names[q]) + " " + INSTRUCTION[lang])
            candidates = list(vals[2*q:2*q+2] + vals[2*(1-q):2*(1-q)+2])
            meta = dict(story=story, a=a, b=b, q=q, own=bits[q],
                        domain=domain, lang=lang, frame=FRAMES[frame],
                        order=order, obj=names[q], second=names[1-q],
                        old=candidates[0], new=candidates[1],
                        other_old=candidates[2], other_new=candidates[3])
            yield meta, "\n".join(lines), SUFFIX[lang], candidates


def check(tokenizer_path):
    """CPU only. Requires the local tokenizer file, never model weights."""
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    for digit in DIGITS:
        assert len(ids(digit)) == 1
    histories = set()
    for domain, lang, mode in product(("booking", "shipping"), ("en", "ko"),
                                      ("base", "focus", "explicit")):
        rows = list(scenarios(domain, lang, mode=mode))
        assert len(rows) == 384
        assert Counter((m["frame"], m["order"]) for m, *_ in rows) == {
            (frame, order): 64 for frame in FRAMES for order in (0, 1)}
        for i, (m, prompt, suffix, options) in enumerate(rows):
            assert 8*m["story"] + 4*m["a"] + 2*m["b"] + m["q"] == i
            assert len(set(options)) == 4 and suffix.endswith(":")
            assert options[m["own"]] == [m["old"], m["new"]][m["own"]]
            for digit in options:
                assert ids(suffix+digit) == ids(suffix)+ids(digit)
            paired = rows[i ^ (2 if m["q"] == 0 else 4)][1]
            if mode == "focus":
                assert prompt == paired and m["second"] not in prompt
                assert not any(v in prompt for v in options[2:])
            else:
                lines = prompt.splitlines()
                assert sum(u != v for u, v in zip(lines, paired.splitlines())) == 1
                assert m["second"] in prompt
                if mode == "explicit":
                    assert options[m["own"]] in lines[3+(m["q"] != m["order"])]
                else:
                    assert all(prompt.count(v) == 1 for v in options)
            if lang == "en" and domain == "booking" and mode == "base" and i % 8 == 0:
                histories.add(tuple(options))
        print(domain, lang, mode, len(rows), len({p for _, p, *_ in rows}), "distinct prompts")
    assert len(histories) == 48
    print("Bare digit ids:", {x: ids(x)[0] for x in DIGITS})


if __name__ == "__main__":
    import sys
    from pathlib import Path
    tag = sys.argv[1] if len(sys.argv) > 1 else "q15"
    check(Path(__file__).resolve().parents[1] / "models" / tag / "tokenizer.json")
