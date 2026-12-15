"""Generate the three balanced variants from a single string and a row index."""
import re


def variants(record,words,row):
    """No prompt siblings, history ID, gold answer or lookup table."""
    info,text,suffix,candidates=record
    if row not in range(4) or len(set(words))!=2:
        raise ValueError("Expected a binary code and one of four row positions")
    pattern=re.compile(r"^Change for the [^\n:]+: ({}|{})\.$".format(*map(re.escape,words)),re.MULTILINE)
    original=list(pattern.finditer(text))
    if len(original)!=4:
        raise ValueError("The supplied template must have four labeled rows")
    chosen=original[row].group(1)
    opposite=next(w for w in words if w!=chosen)
    def hide(s):
        return pattern.sub(lambda match:match[0][:match.start(1)-match.start()]+"*.",s)
    out=[]
    for second in range(4):
        if second==row:
            continue
        new=text
        for j in range(3,-1,-1):
            a,b=original[j].span(1)
            new=new[:a]+(chosen if j in (row,second) else opposite)+new[b:]
        labels=[m.group(1) for m in pattern.finditer(new)]
        assert labels[row]==chosen and labels.count(chosen)==labels.count(opposite)==2
        assert hide(new)==hide(text)
        out.append((info,new,suffix,candidates))
    assert len({t for _,t,_,_ in out})==3
    return out


def decision(original,transformed):
    """Three separate logit vectors. Fall back to F on disagreement, never to gold."""
    from math import fsum,isfinite
    if len(original)!=8 or len(transformed)!=3 or any(len(z)!=8 for z in transformed):
        raise ValueError("This measurement uses eight colors and three prompts")
    if not all(isfinite(v) for z in (original,*transformed) for v in z):
        raise ValueError("Non-finite logit")
    def top(z):
        return z.index(max(z))
    pooled=tuple(fsum(a)/3 for a in zip(*transformed,strict=True))
    vote=[top(z) for z in transformed]
    unanimity=int(len(set(vote))==1)
    if unanimity:
        assert top(pooled)==vote[0]
    return dict(F=top(original),T=top(pooled),S=top(pooled if unanimity else original),
                unanimous=unanimity,answer_scores=pooled)
