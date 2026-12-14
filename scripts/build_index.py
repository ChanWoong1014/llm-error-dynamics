"""Generate a self-contained Korean research index from local UTF-8 CSVs."""
import argparse
from collections import Counter
import csv
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

DIRECTORY = Path(__file__).resolve().parents[1] / "literature"
DEST = DIRECTORY / "index.html"
FIELDS = ["id", "year", "title", "url", "scope", "evidence", "limit", "depth"]
GROUPS = {
    "S": ("state", "상태 추적과 지시 변경"),
    "M": ("mechanism", "내부 표현과 답 선택"),
    "I": ("interventions", "판정 간섭과 개입 대조"),
    "C": ("context", "조언과 지식 충돌"),
    "V": ("vla", "VLA와 행동 신뢰성"),
}
HOSTS = {
    "arxiv.org": "arXiv",
    "aclanthology.org": "ACL Anthology",
    "proceedings.iclr.cc": "ICLR",
    "proceedings.mlr.press": "PMLR",
}


# Each short list addresses a different objection to the paper.
READING = {
    "state": ("상태 간섭", "S01 S08 S11 S13 C08 C19",
              "기존 과제에서 복사나 억제라고 부른 오류가 여기에도 해당할까? 네 후보가 달라도 발생하는 오답과 필요한 갱신이 단서다."),
    "path": ("경로 검증", "S02 S12 M15 M24 M26 I02 I09 I10",
             "한 헤드에서 신호를 읽을 수 있으면 원인도 그곳일까? 앞에서 바꾼 신호를 뒤에서 되돌리는 검증을 살펴보자."),
    "carry": ("헤드 간 전달", "I28 I29 I30 I31 I32",
              "다른 계산 단계가 찾은 위치를 쓰는 선례는 무엇인가? 선택한 위치와 질의 전체를 구분하고, 복구율에 원래 맞았던 질문도 들어가는지 확인하자."),
    "score": ("점수 보정", "I03 I06 I11 I12 I14 I16 I17 I18 I19",
              "평균 질의로 키를 채점한 선례는 I17에서 볼 수 있다. 그 값을 어디서 빼며, 보정 뒤 모델이 어떤 답을 실제로 내는지 비교해 보자."),
    "order": ("문장과 순서", "S15 S18 S24 S25 M21 I07",
              "새 문구에서 성능이 떨어진 이유를 어느 수준까지 구분했을까? 사실과 판정의 순서, 채점 규칙에 주목하자."),
    "rewrite": ("질문과 내부 계산", "I33 I34 I35 I36 I37 I38",
                "질문을 바꿨을 때의 차이가 모델 안에서도 옮겨질까? 전체 헤드 출력, 두 단어의 합과 상대적인 몫을 나누어 보자."),
    "withhold": ("개입을 건너뛸 때", "I39 I40 I41 I42",
                 "선택한 질문에만 개입해 손상이 줄었다면, 덜 바꾼 효과와 잘 고른 효과는 어떻게 가를까? 개입 빈도와 잘못 바뀐 답을 확인하자."),
    "consistency": ("일관성과 정답", "I43 I44 I45 I46 I47",
                    "두 번 다 틀리던 답을 하나 고치면 일관성은 어떻게 될까? 틀린 답의 종류와 개입 뒤 잃은 정답도 비교해 보자."),
    "decoding": ("답을 읽는 방법", "M12 M13 M17 M20 M22 S18 S19",
                 "한 글자의 선택 점수와 실제 생성한 답을 구분하고, 네 답을 함께 맞혀야 하는 이유를 살펴보자."),
    "native": ("원래의 정보 전달", "M15 M27 M36 M37",
               "앞 헤드의 선택을 뒤로 보내면, 원래 모델도 그렇게 썼다는 뜻일까? 직접 경로와 여러 부품의 공동 효과를 확인하자."),
    "roles": ("역할과 이름", "M32 M33 M34 M35",
              "이름이 두 번 등장해도 판정의 주인을 구분하는가? 표지와 순서를 어떻게 바꿨고, 처음에 틀린 쌍을 남겼는지 확인하자."),
    "positions": ("위치와 값", "M27 M28 M29 M30 M31 S02",
                  "위치를 전달하거나 키와 값을 분리하는 연구가 이미 있다. 질문도 정답도 그대로일 때 한 자리의 무관한 신호가 어떻게 개입할 수 있을까?"),
    "robot": ("로봇 확장", "S21 S22 S23 V21 V22",
              "같은 장면에서 지시나 시범을 바꾼 연구가 이미 있다. 한 물건은 옮기고 다른 물건의 목적지는 지키는 과정을 어떻게 검증할까?"),
}


def load_rows():
    rows, seen = [], {}
    for key, (name, group) in GROUPS.items():
        with (DIRECTORY / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, strict=True)
            if reader.fieldnames != FIELDS:
                raise ValueError(f"{name}: unexpected header {reader.fieldnames}")
            for r in reader:
                if None in r or not all(v and v.strip() for v in r.values()):
                    raise ValueError(f"{name}:{reader.line_num} missing field or malformed CSV")
                r = {k: v.strip() for k, v in r.items()}
                code = r["id"]
                if not re.fullmatch(key + r"\d{2,}", code) or not re.fullmatch(r"20\d{2}", r["year"]):
                    raise ValueError(f"Invalid id or year at {code}")
                if not r["depth"].startswith(("본문", "초록")):
                    raise ValueError(f"Unclassified reading depth at {code}")
                url = urlsplit(r["url"])
                if (url.scheme != "https" or url.netloc not in HOSTS or not url.path.strip("/")
                        or re.search(r"\s", r["url"])):
                    raise ValueError(f"Invalid citation URL at {code}")
                canonical = r["url"].rstrip("/")
                if url.netloc == "arxiv.org":
                    match = re.fullmatch(r"/(?:abs|html|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?", url.path)
                    if not match:
                        raise ValueError(f"Unexpected arXiv URL at {code}")
                    canonical = match[1]
                title = re.sub(r" - ACL Anthology$", "", r["title"])
                norm = re.sub(r"\W", "", unicodedata.normalize("NFKC", title).casefold())
                if len(norm) < 8 or "\ufffd" in title:
                    raise ValueError(f"Check title at {code}")
                for field, value in (("id", code), ("url", canonical), ("title", norm)):
                    marker = (field, value)
                    if marker in seen:
                        raise ValueError(f"Duplicate {field} at {seen[marker]} and {code}")
                    seen[marker] = code
                r.update(group=group, key=key, source=HOSTS[url.netloc], title=title,
                         level="body" if r["depth"].startswith("본문") else "abstract")
                rows.append(r)
    if {r["key"] for r in rows} != set(GROUPS):
        raise ValueError("Missing group")
    known = {r["id"] for r in rows}
    for k, (_, ids, _) in READING.items():
        if len(set(ids.split())) != len(ids.split()) or set(ids.split()) - known:
            raise ValueError("Invalid comparison list " + k)
    return rows


def entry(row):
    r = {k: escape(v, quote=True) for k, v in row.items()}
    topics = " ".join(k for k, (_, ids, _) in READING.items() if row["id"] in ids.split())
    return f"""<article data-lists="{topics}" id="{r['id']}" data-topic="{r['key']}" data-year="{r['year']}" data-level="{r['level']}">
  <div class="meta">
    <span class="code">{r['id']}</span><span class="topic">{r['group']}</span>
    <span>{r['year']}</span><span class="depth">{r['depth']}</span>
    <label class="pick"><input type="checkbox" aria-label="{r['id']} 비교 선택">비교</label>
  </div>
  <h2>{r['scope']}</h2>
  <a class="paper" href="{r['url']}" target="_blank" rel="noopener noreferrer" lang="en"><span>{r['title']}</span><b>{r['source']} ↗</b></a>
  <dl>
    <div><dt>핵심 근거</dt><dd>{r['evidence']}</dd></div>
    <div><dt>한계와 후속 질문</dt><dd>{r['limit']}</dd></div>
  </dl>
</article>"""


PAGE = r'''<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>LLM과 VLA 신뢰성 연구 · 선행연구 비교</title>
<style>
:root{--ink:#172c3d;--muted:#475f70;--green:#076657;--line:#d6e0e4;--faint:#edf4f6}
*{box-sizing:border-box}
body{margin:0;background:#f6f8f9;color:var(--ink);font:16px/1.67 "Pretendard","Apple SD Gothic Neo","Malgun Gothic",system-ui,sans-serif;word-break:keep-all;overflow-wrap:anywhere}
[hidden]{display:none!important}
main,header>div,footer{max-width:1120px;margin:auto;padding-inline:clamp(16px,4vw,48px)}
header{background:#142f40;color:#fff;border-top:5px solid #53c2ae;padding-block:34px 29px}
.kicker{font-size:13px;letter-spacing:.06em;color:#a3e5d6;font-weight:700}
h1{font-size:clamp(25px,4vw,38px);line-height:1.35;letter-spacing:-.035em;margin:.28em 0 .4em}
header p{color:#e6eef4;margin:0;font-size:15px}
header strong{font-size:1.12em;color:white}
main{padding-top:24px}
.controls{background:white;border:1px solid var(--line);border-radius:12px;padding:18px 20px}
.fieldset{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:15px}
button,input,select{font:inherit;color:inherit;min-width:0;max-width:100%}
button,select,input[type=search]{background:white;border:1px solid #b6c8d1;border-radius:7px;padding:8px 12px;font-size:14px}
button,select,.pick{cursor:pointer}
button:hover,select:hover{background:var(--faint)}
:focus-visible{outline:3px solid #b9590e;outline-offset:3px}
button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:white}
button span{font-size:.92em;font-variant-numeric:tabular-nums;margin-left:6px}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 145px 165px auto;gap:12px;align-items:end}
.grid label{display:grid;gap:4px;color:var(--muted);font-size:13px;font-weight:600}
.grid input,.grid select,.grid button{height:43px;width:100%;color:var(--ink);font-size:15px;font-weight:400}
#hint{margin:12px 0 0;padding:12px 15px;border-left:3px solid #0a7066;background:#ebf7f4;line-height:1.65;font-size:15px}
.help{font-size:13px;color:var(--muted);margin:12px 0 0}
.bar{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin:18px 0 12px}
#status{margin-right:auto;font-variant-numeric:tabular-nums;font-weight:700}
#clear-picks{border-color:transparent;background:transparent;color:var(--muted);text-decoration:underline;text-underline-offset:4px}
article{background:white;border:1px solid var(--line);border-radius:12px;margin:0 0 15px;padding:20px 24px;scroll-margin-top:12px}
article.chosen,article:target{border-color:var(--green);box-shadow:inset 3px 0 var(--green)}
.meta{display:flex;align-items:center;flex-wrap:wrap;gap:6px 11px;font-size:13px;color:var(--muted)}
.code{font:700 13px/1.4 ui-monospace,"Consolas",monospace;background:var(--faint);border-radius:4px;padding:4px 7px}
.topic{font-weight:700}
.depth{color:var(--green)}
[data-level=abstract] .depth{color:#805115}
.pick{margin-left:auto;display:inline-flex;align-items:center;gap:6px;padding:4px 0}
.pick input{accent-color:var(--green);width:18px;height:18px;margin:0}
h2{font-size:clamp(18px,2.4vw,22px);line-height:1.45;letter-spacing:-.025em;margin:10px 0 5px}
.paper{display:flex;align-items:baseline;gap:10px;justify-content:space-between;color:#24557c;text-decoration:none;font-size:15px;line-height:1.5}
.paper span{text-decoration:underline;text-decoration-color:#b6c8d1;text-underline-offset:4px;word-break:normal}
.paper:hover span{text-decoration-color:currentColor}
.paper b{font-weight:600;white-space:nowrap;font-size:13px}
dl{display:grid;grid-template-columns:1fr 1fr;margin:17px 0 0;border-top:1px solid var(--line);padding-top:15px;gap:22px}
dl>div+div{border-left:1px solid var(--line);padding-left:22px}
dt{font-size:13px;color:var(--green);font-weight:700}
dl>div+div dt{color:#8b4b1d}
dd{margin:4px 0 0;font-size:15px}
footer{font-size:13px;color:var(--muted);padding-block:8px 60px}
#toplink{position:fixed;bottom:16px;right:16px;padding:7px 13px;text-decoration:none;background:#19384c;color:white;border-radius:24px;font-size:13px}
#empty{text-align:center;padding:40px 10px;color:var(--muted)}
.nojs .controls,.nojs .pick,.nojs .bar{display:none}
@media(max-width:760px){
 .grid{grid-template-columns:1fr 1fr}.grid label:first-child,.grid button{grid-column:1/-1}
 .controls,article{padding:15px}.paper{display:block}.paper b{display:block;margin-top:5px}
 dl{grid-template-columns:1fr;gap:12px}dl>div+div{padding:0;border:none}
 .fieldset button{padding:7px 10px}#status{width:100%}
}
@media(max-width:430px){.meta{gap:6px}.pick{margin-left:0}.fieldset{gap:6px}.depth{flex-basis:auto}}
@media print{
 body,header{background:#fff;color:black}main,header>div,footer{padding:0}
 header{padding:8px 0;border:none}.kicker,header p,header strong{color:#222}
 .controls,.pick,#toplink,.bar button{display:none}article{break-inside:avoid;padding:10px}
 .paper{display:block}.paper b{display:none}.paper:after{display:block;content:attr(href);font-size:11px}
}
</style>
</head>
<body id="top" class="nojs">
<header><div>
<div class="kicker">연구 문헌집 &nbsp; / &nbsp; LLM · VLA</div>
<h1>모델의 판단과 행동은 언제 달라지는가?</h1>
<p><strong>전체 {{TOTAL}}편</strong> &nbsp; · &nbsp; 관련 본문 발췌 검토 {{BODY}}편 &nbsp; · &nbsp; 비교 주제 {{ROUTES}}개</p>
</div></header>
<main>
<noscript><p>검색과 필터에는 자바스크립트가 필요합니다. 아래에서 전체 문헌을 읽을 수 있습니다.</p></noscript>
<section class="controls" aria-label="문헌 검색과 필터">
  <div role="group" aria-label="주제" class="fieldset">{{TOPICS}}</div>
  <div class="grid">
    <label>문헌 검색<input type="search" id="query" placeholder="예) 지시 변경, activation patching, S01" autocomplete="off"></label>
    <label>연도<select id="year"><option value="">전체 연도</option>{{YEARS}}</select></label>
    <label>논문과 비교하기<select id="level"><option value="">전체 문헌</option>{{READING}}</select></label>
    <button id="reset" type="button">필터 초기화</button>
  </div>
  <p id="hint" role="status" hidden></p>
  <p class="help">여러 단어는 모두 포함해야 합니다. 비교할 논문을 표시하면 주제가 달라도 모아 볼 수 있습니다. 검색은 오프라인에서 작동하며 원문 링크는 새 탭에서 열립니다.</p>
</section>
<div class="bar">
  <output id="status" aria-live="polite" aria-atomic="true">전체 {{TOTAL}}편</output>
  <button id="selected" type="button" aria-pressed="false">선택만 보기 (0)</button>
  <button id="clear-picks" type="button">선택 해제</button>
</div>
<div id="empty" hidden><p>해당하는 문헌이 없습니다.</p><button id="again" type="button">전체 문헌 보기</button></div>
<section aria-label="문헌별 근거와 한계">{{ROWS}}</section>
</main>
<footer>본문 확인에는 관련 절을 발췌해 읽은 경우가 포함됩니다. 검토 범위와 심사 여부는 별개입니다. 연도는 각 목록에 기록된 출판 또는 최초 공개 연도입니다. 한계와 후속 질문에는 이번 연구를 위한 검토 의견이 포함됩니다.</footer>
<a href="#top" id="toplink">맨 위로 ↑</a>
<script>
"use strict";
const byId=id=>document.getElementById(id);
const norm=t=>t.normalize("NFKC").toLowerCase().replace(/[-‐‑–—.,/()·]+/gu," ").trim();
const query=byId("query"),year=byId("year"),level=byId("level"),selected=byId("selected");
const tabs=[...document.querySelectorAll("button[data-topic]")];
const papers=[...document.querySelectorAll("article")].map(el=>({
  el, check:el.querySelector("input"),
  data:el.dataset, text:norm(el.textContent+" "+el.querySelector("a").href)
}));
let topic="",only=false;
function display(){
  const terms=norm(query.value).split(/\s+/u);
  const hint=byId("hint");
  hint.hidden=!level.value;
  hint.textContent=level.selectedOptions[0].dataset.guide||"";
  let count=0,picked=0;
  for(const {el,check,data,text} of papers){
    const show=(!only||check.checked)&&(!topic||data.topic===topic)
      &&(!year.value||data.year===year.value)&&(!level.value||data.lists.split(" ").includes(level.value))
      &&terms.every(term=>text.includes(term));
    el.hidden=!show;
    el.classList.toggle("chosen",check.checked);
    count+=Number(show); picked+=Number(check.checked);
  }
  for(const btn of tabs) btn.setAttribute("aria-pressed",String(btn.dataset.topic===topic));
  byId("status").textContent="검색 결과 "+count+"편 / 전체 "+papers.length+"편";
  byId("empty").hidden=count!==0;
  byId("clear-picks").hidden=picked===0;
  selected.disabled=picked===0&&!only;
  selected.textContent=(only?"선택 보기 종료 (":"선택만 보기 (")+picked+")";
  selected.setAttribute("aria-pressed",String(only));
}
function reset(){
  query.value="";year.value="";level.value="";topic="";only=false;
  display();
}
for(const btn of tabs) btn.addEventListener("click",()=>{topic=btn.dataset.topic;display()});
for(const p of papers) p.check.addEventListener("change",()=>{
  if(only&&!papers.some(x=>x.check.checked)) only=false;
  display();
});
query.addEventListener("input",display);
year.addEventListener("change",display);
const routeKey=location.hash.slice(1);
if([...level.options].some(o=>o.value===routeKey))level.value=routeKey;
level.addEventListener("change",display);
selected.addEventListener("click",()=>{
  if(!only){query.value="";year.value="";level.value="";topic=""}
  only=!only;display();
});
byId("clear-picks").addEventListener("click",()=>{
  for(const p of papers) p.check.checked=false;
  only=false;display();
});
byId("reset").addEventListener("click",reset);
byId("again").addEventListener("click",()=>{reset();query.focus()});
display();
document.body.classList.remove("nojs");
</script>
</body>
</html>
'''


def build(rows):
    counts = Counter(r["key"] for r in rows)
    bodies = sum(r["level"] == "body" for r in rows)
    topics = ['<button type="button" data-topic="" aria-pressed="true">전체<span>%d</span></button>' % len(rows)]
    for key, (_, label) in GROUPS.items():
        topics.append(f'<button type="button" data-topic="{key}" aria-pressed="false">{label}<span>{counts[key]}</span></button>')
    years = sorted({r["year"] for r in rows}, reverse=True)
    replacements = {
        "TOTAL": str(len(rows)), "BODY": str(bodies), "ROUTES": str(len(READING)),
        "READING": "".join(f'<option value="{k}" data-guide="{escape(guide, quote=True)}">{title} ({len(ids.split())})</option>'
                           for k, (title, ids, guide) in READING.items()),
        "TOPICS": "\n".join(topics),
        "YEARS": "".join(f'<option value="{y}">{y}년</option>' for y in years),
        "ROWS": "\n".join(entry(r) for r in rows),
    }
    return re.sub(r"\{\{([A-Z]+)}}", lambda m: replacements[m[1]], PAGE)


class Audit(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack, self.links, self.articles, self.ids = [], [], [], set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            assert a["id"] not in self.ids
            self.ids.add(a["id"])
        assert "src" not in a and tag not in ("iframe", "link", "img")
        if tag == "article":
            self.articles.append(a["id"])
        if tag == "a" and a["href"] != "#top":
            self.links.append(a["href"])
        if tag not in ("meta", "input"):
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack.pop() == tag, tag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without changing the HTML")
    args = parser.parse_args()
    rows = load_rows()
    content = build(rows)
    audit = Audit()
    audit.feed(content)
    audit.close()
    assert not audit.stack
    assert audit.articles == [r["id"] for r in rows]
    assert audit.links == [r["url"] for r in rows]
    assert "{{" not in content and "url(" not in content and "fetch(" not in content
    if args.check:
        if DEST.read_text(encoding="utf-8") != content:
            raise SystemExit("HTML differs from CSVs; rerun scripts/build_index.py")
    else:
        DEST.write_text(content, encoding="utf-8", newline="\n")
    print(f"Validated {len(rows)} articles and matching source links")
    print(Counter(r["group"] for r in rows), Counter(r["level"] for r in rows))


if __name__ == "__main__":
    main()
