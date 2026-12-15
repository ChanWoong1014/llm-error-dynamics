"""D546 controls fixed in scope_checks.md. Only reuse masks from scope_metrics."""
import argparse
from collections import Counter
from fractions import Fraction

import panel as p
import scope_metrics as m

PAIRS=("M-B","M-C","M-V","V-C","M-T","M-0","V-0")


def percent(value):
    return round(float(value*100),6)


def calculate(tag,sample,cases,overview):
    assert len(sample)==len(cases)==546
    group=[]
    services=[]
    exact={method:[] for method in ("M","B","C","V","T","0")}
    for i,(row,trial) in enumerate(zip(sample,cases,strict=True)):
        assert trial["truth"]==row["truth"] and trial["tag"]==tag
        assert int(trial["pair"])==int(row["pair"])==i//2 and int(trial["index"])==i
        n=int(row["size"])
        truth=row["truth"]
        k=truth.count("1")
        assert (k==0)==(i%2==0)
        group.append("zero" if not k else "one" if k==1 else "both2" if k==n else "partial2")
        if i%2==0:
            services.append(row["service"])
        assert services[-1]==row["service"]
        assert all(x<=y for x,y in zip(trial["M"],trial["B"],strict=True))
        assert "0" in trial["M"] and trial["T"].count("1")<=1
        for name in exact:
            pred="0"*n if name=="0" else trial[name]
            assert len(pred)==n and set(pred)<={"0","1"}
            exact[name].append(int(pred==truth))
    assert Counter(group)==dict(zero=273,one=179,partial2=66,both2=28)
    assert len(services)==273 and len(set(services))==16
    joined={k:[a*b for a,b in zip(vals[::2],vals[1::2],strict=True)] for k,vals in exact.items()}
    for name in exact:
        if name=="0":
            assert sum(exact[name])==273 and not any(joined[name])
        else:
            row,=[r for r in overview if r["method"]==name]
            assert sum(exact[name])==int(row["exact"])
            assert sum(joined[name])==int(row["pair_success"])
    counts,omissions,mixtures=[],[],[]
    for contrast in PAIRS:
        a,b=contrast.split("-")
        x,y=exact[a],exact[b]
        values=[u-v for u,v in zip(x,y,strict=True)]
        pairs=[u-v for u,v in zip(joined[a],joined[b],strict=True)]
        total=0
        for cell in ("zero","one","partial2","both2"):
            tab=Counter((x[i],y[i]) for i,g in enumerate(group) if g==cell)
            up,down=tab[1,0],tab[0,1]
            if contrast=="M-B":
                assert cell!="zero" or down==0
                assert cell!="both2" or up==0
            assert sum(tab.values())==group.count(cell)
            total+=up-down
            counts.append(dict(tag=tag,contrast=contrast,group=cell,n=sum(tab.values()),
                               shared=tab[1,1],first_only=up,second_only=down,neither=tab[0,0],
                               delta=up-down))
        assert total==sum(values)
        covered=correct=both=0
        for omit in sorted(set(services)):
            left=[i for i,t in enumerate(services) if t!=omit]
            n=len(left)
            answer_delta=sum(values[2*i]+values[2*i+1] for i in left)
            pair_delta=sum(pairs[i] for i in left)
            covered+=n
            correct+=answer_delta
            both+=pair_delta
            omissions.append(dict(tag=tag,contrast=contrast,omit=omit,pairs=n,dialogs=2*n,
                                  exact_delta=answer_delta,exact_pp=percent(Fraction(answer_delta,2*n)),
                                  both_delta=pair_delta,both_pp=percent(Fraction(pair_delta,n))))
        assert (covered,correct,both)==(15*273,15*sum(values),15*sum(pairs))
        for rate in (10,50,90):
            q=Fraction(rate,100)
            def weighted(seq):
                return ((1-q)*sum(seq[::2])+q*sum(seq[1::2]))/273
            delta=weighted(x)-weighted(y)
            assert delta==weighted(values)
            if rate==50:
                assert delta==Fraction(total,546)
            mixtures.append(dict(tag=tag,contrast=contrast,change_percent=rate,
                                 first_percent=percent(weighted(x)),second_percent=percent(weighted(y)),
                                 delta_pp=percent(delta)))
    return dict(overlap=counts,omissions=omissions,mixtures=mixtures)


def run(tag,write):
    stem="scope_"+tag+"_"
    def rows(name):
        return list(p.read_csv(p.OUT/(stem+name+".csv")))
    tables=calculate(tag,m.validate(),rows("cases"),rows("overview"))
    for name,data in tables.items():
        p.export(p.OUT/(stem+name+".csv"),p.csv_bytes(data),write)
    print(tag,"checked paired counts, leave-one-service-out and assumed correction rates",
          {key:len(rows) for key,rows in tables.items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=p.HEADS,required=True)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        ap.error("Enable assertions")
    run(args.tag,args.write)
