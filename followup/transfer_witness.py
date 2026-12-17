"""Check if a single literal-input answer table can attain Appendix P's bound.

Post hoc finite-corpus certificate. The table has access to test answers. It is
neither a predictor nor an estimator for the performance on future histories.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product
import json

import panel as p
import transfer_ceiling as t
from transfer_rows import rows, one


def blocks(tag):
    truth={(r["domain"],int(r["index"]),int(r["order"])):r
           for r in rows("cross.predictions",tag,code="ab",rule=1)}
    bank=t.c.bank()
    data=defaultdict(dict)
    observed=defaultdict(dict)
    for (i,dom,code),tabs in t.cr.load(tag,{}):
        if code!="ab":
            continue
        for o in (0,1):
            row=truth.pop((dom,i,o))
            graphs,names=t.primary(bank[i],dom,o,tabs[1,o],row["gold"])
            for r in ("R","N"):
                keys,gold,_,bad=graphs[r]
                # The dictionary key contains no ordinal or hidden selection output.
                inputs=tuple(names[k] for k in keys)
                assert (i,o) not in data[dom,r]
                data[dom,r][i,o]=(inputs,gold,bad)
                for j,k in enumerate(inputs):
                    for mode in ("U","X"):
                        ans=row[r+"_"+mode][j]
                        assert observed[dom,r,mode].setdefault(k,ans)==ans
    assert not truth and len(data)==4 and all(len(b)==192 for b in data.values())
    return data


def score(block,fixed):
    inputs,gold,bad=block
    mask=t.ALL
    for j,k in enumerate(inputs):
        if k in fixed and fixed[k]!=gold[j]:
            mask &= ~(1<<(j%16))
    best=t.optimum(bad,mask)
    return t.edge_count(best),best


def components(together):
    todo=set(together)
    while todo:
        seed=min(todo)
        todo.remove(seed)
        stack=[seed]
        found={seed}
        while stack:
            for b in sorted(together[stack.pop()]&todo):
                found.add(b)
                stack.append(b)
                todo.remove(b)
        yield sorted(found)


def independent_upper(group,items):
    """Rebuild all constraints on literal tuples and enumerate maximal cliques.

    Each vertex represents four questions. The objective counts neighbors
    *within* the same block. It is monotone so a maximal clique suffices.
    This check does not use the fixed answer enumeration or the per-block masks.
    """
    needs={}
    for b in group:
        inputs,gold,_=items[b]
        for x in range(16):
            needs[b,x]={inputs[j]:gold[j] for j in range(x,64,16)}
            assert len(needs[b,x])==4
    neighbors={v:set() for v in needs}
    for x,y in combinations(needs,2):
        if all(needs[y].get(k,a)==a for k,a in needs[x].items()):
            neighbors[x].add(y)
            neighbors[y].add(x)

    def visit(possible,done,chosen):
        if not possible and not done:
            return sum((b,x^(1<<i)) in chosen and not (x>>i)&1
                       for b,x in chosen for i in range(4))
        pivot=max(possible|done,key=lambda v:len(neighbors[v]&possible))
        best=0
        for v in sorted(possible-neighbors[pivot]):
            best=max(best,visit(possible&neighbors[v],done&neighbors[v],chosen|{v}))
            possible.remove(v)
            done.add(v)
        return best

    return visit(set(neighbors),set(),set())


def recount(items,table):
    # Direct evaluation from the literal response table. Enumerate each bit
    # flip twice, independent of the objective used by the graph optimizer.
    total=0
    for inputs,gold,_ in items.values():
        complete=[all(table[inputs[j]]==gold[j] for j in range(s,64,16))
                  for s in range(16)]
        total+=sum(complete[s] and complete[s^(1<<i)] for s in range(16) for i in range(4))
    assert total%2==0
    return total//2


def solve(items):
    where=defaultdict(set)
    need=defaultdict(Counter)
    for b,(inputs,gold,_) in items.items():
        for k,y in zip(inputs,gold,strict=True):
            where[k].add(b)
            need[k][y]+=1
    shared=[k for k in where if len(where[k])>1]
    link=sorted(k for k in shared if len(need[k])>1)
    together={b:set() for b in items}
    for k in link:
        for b in where[k]:
            together[b].update(where[k])

    local={b:score(items[b],{})[0] for b in items}
    table={}
    decisions=[]
    upper=0
    for group in components(together):
        # Only cross-block inputs with incompatible demands need a joint search.
        # An unrequested answer never increases the score for any block.
        variables=[k for k in link if where[k].intersection(group)]
        best=-1
        trials=0
        for values in product(*(sorted(need[k]) for k in variables)):
            trials+=1
            fixed=dict(zip(variables,values,strict=True))
            current=[score(items[b],fixed) for b in group]
            n=sum(s[0] for s in current)
            if n>best:
                best=n
                assignment=fixed
                masks=[s[1] for s in current]
        if len(group)>1:
            assert independent_upper(group,items)==best
            decisions.append(dict(blocks=group,variables=len(variables),trials=trials,
                                  separate=sum(local[b] for b in group),joint=best))
        upper+=best
        for k,y in assignment.items():
            assert table.setdefault(k,y)==y
        for b,mask in zip(group,masks,strict=True):
            inputs,gold,_=items[b]
            for j,k in enumerate(inputs):
                if (mask>>(j%16))&1:
                    assert table.setdefault(k,gold[j])==gold[j]

    for k,votes in need.items():
        table.setdefault(k,min(votes,key=lambda v:(-votes[v],v)))
    assert set(table)==set(where)
    assert recount(items,table)==upper<=sum(local.values())
    return dict(inputs=len(where),repeated=len(shared),incompatible=len(link),
                components=len(decisions),separate=sum(local.values()),global_max=upper,
                loss=sum(local.values())-upper,detail=decisions),table,local


def test():
    def sample(label,token):
        keys=tuple((q,(s>>(3-q))&1,"all" if q==0 else label) for q,s in t.POINTS)
        gold="".join(str(token+((s>>(3-q))&1)) for q,s in t.POINTS)
        return keys,gold,t.geometry(keys,gold)[-1]
    same=solve({0:sample(0,0),1:sample(1,0)})[0]
    mixed=solve({0:sample(0,0),1:sample(1,2)})[0]
    assert same["global_max"]==same["separate"]==64
    assert mixed["global_max"]==32 and mixed["separate"]==64
    assert mixed["incompatible"]==2
    # One common answer can be shared by both blocks. The other cannot.
    a=sample(0,0)
    b=sample(1,0)
    gb="".join("3" if k[0]==0 and y=="1" else y for k,y in zip(b[0],b[1],strict=True))
    one_bit=solve({0:a,1:(b[0],gb,t.geometry(b[0],gb)[-1])})[0]
    assert one_bit["incompatible"]==1 and one_bit["global_max"]==44


def example(items):
    """Appendix P's two histories. Inspect what happens if 'egg' has one answer."""
    a,b=(50,0),(56,0)
    both=set(items[a][0])&set(items[b][0])
    k,=[k for k in both if "final color of the egg?" in k[0]]
    assert "Change for the remote: B." in k[0]
    assert "of the remote is brown." in k[0] and "of the remote was green." in k[0]
    assert k[1]=="The final color is" and len(k[2])==8
    still={word:[score(items[i],{k:str(v)})[0] for i in (a,b)]
           for v,word in enumerate(k[2])}
    # The other common input asks about the remote. Its required answer is unique.
    remote,=both-{k}
    assert {remote[2][int(items[i][1][j])] for i in (a,b)
            for j,s in enumerate(items[i][0]) if s==remote}=={"brown"}
    return dict(blocks=[a,b],body=k[0],prefix=k[1],
                requested=[sorted({k[2][int(items[i][1][j])] for j,s in enumerate(items[i][0]) if s==k})
                           for i in (a,b)],
                free=[score(items[i],{})[0] for i in (a,b)],fixed=still)


def evaluate(tag,show=None):
    out=[]
    for (dom,r),items in sorted(blocks(tag).items()):
        if show and (dom,r)!=show:
            continue
        info,table,local=solve(items)
        by_block={(int(z["index"]),int(z["order"])):int(z["hi_edits"])
                  for z in rows("limits.context",tag,domain=dom,reader=r)}
        ref=one("limits.ceiling",tag,domain=dom,reader=r)
        assert local==by_block and info["separate"]==int(ref["hi_edits"])
        assert sum(len(set(x[0])) for x in items.values())==int(ref["cells"])
        entries=[[body,suffix,words,words[int(y)]] for (body,suffix,words),y in sorted(table.items())]
        out.append(dict(model=tag,domain=dom,reader=r,**info,sha256=p.fingerprint(entries)))
        if (tag,dom,r)==("q15","color","R"):
            e=example(items)
            pair,=[v for v in info["detail"] if v["blocks"]==e["blocks"]]
            assert sum(e["free"])==pair["separate"]
            assert max(sum(x) for x in e["fixed"].values())==pair["joint"]
            out[-1]["example"]=e
        if show:
            out[-1]["answer_table"]=entries
    return out


@lru_cache(None)
def verified():
    test()
    return [r for tag in ("g2","q15") for r in evaluate(tag)]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table",nargs=3,metavar=("MODEL","DOMAIN","READER"))
    parser.add_argument("--json",action="store_true")
    parser.add_argument("--test",action="store_true")
    a=parser.parse_args()
    if a.test:
        test()
        print("Cross-history response-table fixtures passed")
    elif a.table:
        tag,dom,reader=a.table
        if tag not in ("g2","q15") or dom not in ("color","location") or reader not in ("R","N"):
            parser.error("Use --table {g2,q15} {color,location} {R,N}")
        print(json.dumps(evaluate(tag,(dom,reader))[0],ensure_ascii=False,indent=2))
    elif a.json:
        print(json.dumps(verified(),indent=2))
    else:
        print("model domain selector distinct repeated incompatible components separate global lost")
        for row in verified():
            print(*(row[k] for k in ("model","domain","reader","inputs","repeated","incompatible",
                                      "components","separate","global_max","loss")))
