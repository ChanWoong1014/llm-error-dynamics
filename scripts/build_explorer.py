"""Build the repository's offline, dependency-free data companion from scored runs."""
import csv,json,math
from pathlib import Path
from collections import defaultdict
from answer_view import pack
from mass_view import pack_mass
from common_view import pack_grid
from source_view import pack_source
from site_view import pack_sites
from role_view import pack_roles,include_roles
import boundary_view,word_view,bit_view
from carry_view import pack_four
from withhold_view import pack_withhold
from phrase_view import pack_forms,pack_rewrites

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results/stage2'
OUT=ROOT/'output'/'explorer.html'
TAGS={'g2':'Granite 3.3 2B','q15':'Qwen2.5 1.5B','k21':'Kanana 1.5 2.1B','s17':'SmolLM2 1.7B','q3':'Qwen2.5 3B'}
METHODS={'base':'원래 계산','one_route':'대상 판정으로 옮김','one_mask':'타인 판정 차단','one_x0':'헤드 하나 제거',
         'three_x0':'헤드 셋 제거','one_anti-route':'반대 방향','one_ortho':'직교 방향','balanced':'두 입력 평균',
         'one_match':'같은 양을 전체에서 조달','focus':'대상 기록만 유지','pair':'쌍 손실 게이트','ce':'정답 학습 게이트',
         'shuffle':'게이트 섞기','direct_route':'판정 V로 헤드 선정','whole_route':'전체 출력으로 선정','ce_route':'정답 손실로 선정',
         'rule_then_read':'판정 규칙과 발화 추출','only_decision':'대상 판정만 유지','only_record':'대상 내역만 유지',
         'one_sym1':'양방향 편향 1','one_ratio4':'목표 가중치 비 4','one_boost4':'대상만 4배 강조','explicit':'최종 값 표기 대조'}
METHODS.update({'query_hard':'두 질문 차이로 한쪽 선택','query_soft':'질문 차이에 따라 배분','query_reverse':'질문 차이의 반대쪽',
         'hard_raw':'원래 큰 쪽 선택','erase_p':'공통 선호 제거','erase_m':'일치 성분 제거','only_m':'일치 성분만 보존',
         'uniform':'두 판정에 균등 배분','score_diff':'두 질문의 출력 점수 차','route':'주인 제공 후 이동',
         'anti':'다른 물건으로 이동','parallel':'승인 축만 이동','residual':'승인 축에 직교한 부분','minus':'승인 축 부호 반전',
         'center_z':'승인 축 좌표 고정','equal_ortho':'동일 길이 직교','early':'이름 위치에서 판정 조정',
         'delimiter':'이름 위치에서 판정 직후 조정','status':'이름 위치에서 판정 조정','both':'판정과 직후를 함께 조정',
         'reader':'받는 헤드만 조정','last':'보내는 헤드의 마지막','ortho':'동일 길이 직교','mask':'다른 대상 차단',
         'block_head':'교정 후 받는 헤드 복원','only_head':'받는 헤드만 이식','block_edge':'교정 후 이름 V 복원',
         'only_edge':'이름 V만 이식','neighbor':'옆 헤드','mark':'물음표에서 조정','match':'같은 증량','boost4':'대상 4배',
         'meanq':'평균 질의로 보정','lexicon':'단어쌍 평균으로 보정','constant':'전체 평균으로 보정','paired':'두 질문으로 보정',
         'drop_k':'키 변화 제거','drop_q':'질의 변화 제거','all_p':'공통 선호 제거','plane':'두 방향 평면으로 이동'})
METHODS.update({'meanq_hard':'평균 질의 부호','meanq_reverse':'평균 질의 반대 방향','lexicon_hard':'단어쌍 부호',
         'raw_hard':'원래 비율의 부호','paired_hard':'두 질문 대조 부호','null_hard':'이름을 뺀 질문 대조 부호',
         'one_anti':'반대 방향','cut03':'이름의 K와 V만 이식','cut12':'이름 이후만 이식','cut01':'이름 K만 이식',
         'cut02':'이름 V만 이식','cut04':'남은 질문만 이식','cut08':'답변 형식만 이식','center':'이력 공통 벡터',
         'contrast':'판정 차만','except_contrast':'판정 차 제외','except_center':'이력 공통 제외','reversed':'판정 반전',
         'constant_vec':'고정 벡터','base_threshold':'기본과 절편','delimiter_threshold':'조정과 절편',
         'word_change':'변경 규칙 축','word_keep':'유지 규칙 축','common':'두 축의 합','literal':'두 축의 차',
         'original':'기존 승인 축','mix':'교호 성분 제거','k_left':'첫째 키 성분 제거','k_right':'둘째 키 성분 제거',
         'fixed':'상수 성분 제거'})
METHODS.update({'amplify':'키 방향 증폭','perp':'직교 방향 대조','project':'키 방향 제거','all_k':'공통 K 제거',
                'phase':'회전 편차 제거','body':'평균 회전 성분 제거','embedding':'입력 기여 제거',
                'attention':'앞선 어텐션 합 제거','mlp':'앞선 MLP 합 제거','norm':'정규화 기여 제거',
                'winner':'개발에서 고른 부품 제거','except_winner':'선택 부품 외 K 제거',
                'native_base':'일반 순전파 기본','native_meanq':'일반 순전파 평균 질의','native_project':'일반 순전파 키 방향 제거'})
def read(p):
    with (D/p).open(encoding='utf8') as f:yield from csv.DictReader(f)

def slice_cases(tag,stem,domain,split,modes,case_defs):
    if not (D/f'{tag}_{stem}.csv').is_file():return {}
    choices=defaultdict(dict);margins=defaultdict(dict)
    for r in read(f'{tag}_{stem}.csv'):
        if r['domain']!=domain or r['split']!=split or r['mode'] not in modes:continue
        idx=8*int(r['story'])+int(r['a'])*4+int(r['b'])*2+int(r['q'])
        if idx%8==0:
            desc=[r[k] for k in ('obj','second','old','new','other_old','other_new','order','frame')]
            assert case_defs.setdefault(idx//8,desc)==desc
        mo=r['mode']
        assert idx not in margins[mo]
        choices[mo][idx]=r['choice'];margins[mo][idx]=int(round(float(r['margin'])*100))
    out={}
    for mode in modes:
        if mode not in choices:continue
        n=len(choices[mode]);assert n==len(case_defs)*8
        out[mode]={'c':''.join(choices[mode][i] for i in range(n)),'z':[margins[mode][i] for i in range(n)]}
    return out

def offset_view():
    if not (D/'offset_sweep.csv').is_file():return {}
    from offset_stats import groups,GRID,PARTS
    rows=list(read('offset_sweep.csv'));data={}
    for t in ('g2','q15'):
        batches=groups(t)
        for sp,n in PARTS.items():
            options={}
            for mode in ('base','uniform','meanq'):
                r,=[r for r in rows if r['tag']==t and r['split']==sp and r['mode']==mode]
                assert r['other']=='0'
                order=[batches[sp,mode][(i,*k)] for i in range(n) for k in GRID]
                vals=[x[0] for x in order]
                assert all((v>0)==c for v,c,_ in order)
                # Convert D > t to D + b > 0 for the reader's additive control.
                options[mode]=dict(scores=vals,original=int(r['original']),peak=int(r['peak_count']),
                            transfer=int(r['trained_count']),fit=-float(r['trained_threshold']),
                            best=-float(r['peak_threshold']),possible=int(r['possible']))
            data[t+'_'+sp]=options
    return data

def generate():
    defs={};views={}
    for label,stem,d,s,methods in [
        ('색상 · 추가 확인 96','confirm_fast','color','confirm',list(METHODS)[:8]),
        ('주인과 질문 교차 128','binding','color','binding',
         ['base','query_hard','hard_raw','erase_p','erase_m','only_m','query_soft','query_reverse','uniform','score_diff','route','anti']),
        ('전체 순전파 재검증 160','native_holdout','color','blind',
         ['base','one_route','one_mask','one_match','one_anti-route','one_ortho','ce','pair','shuffle','focus']),
        ('질문 속 이름 · 확인 320','edge','color','edge',
         ['base','delimiter','both','status','block_head','only_head','block_edge','only_edge','anti','ortho','mark',
          'neighbor','last','reader','mask','match','boost4']),
        ('질문 속 이름 · 탐색 160','early','color','bridge',['base','delimiter','both','early','last','reader','anti','ortho']),
        ('판정 신호의 방향 96','polarity','color','signal',['base','one_route','parallel','residual','minus','center_z','equal_ortho']),
        ('질문 하나로 보정 160','preference','color','pref',['base','meanq','lexicon','constant','paired','drop_k',
           'drop_q','all_p','uniform','meanq_hard','meanq_reverse','route','paired_hard','raw_hard']),
        ('키 방향과 회전 · 128','writer','color','direct',
         ['base','project','meanq','uniform','perp','amplify','route','all_k','phase','body','embedding','attention',
          'mlp','norm','winner','except_winner','native_base','native_project','native_meanq']),
        ('조정 신호의 전달 · 새 640','relay_new','color','relay_new',
         ['base','delimiter','cut03','cut12','cut01','cut02','cut04','cut08','center','contrast','except_center',
          'except_contrast','reversed','constant_vec','base_threshold','delimiter_threshold']),
        ('새 물건과 질문 96','transfer','inventory','transfer',['base','one_route','one_mask','one_x0','one_match','one_anti-route','one_ortho','focus']),
        ('독립 검증 160 · 판정 조절','blind_compare','color','blind',['base','one_route','one_match','one_mask','one_x0','one_anti-route','one_ortho','one_sym1','one_ratio4']),
        ('독립 검증 160 · 게이트','gates','color','blind',['base','pair','ce','shuffle','one_x0']),
        ('독립 검증 160 · 선정 기준','sites','color','blind',['base','whole_route','direct_route','ce_route'])]:
        def_key=s
        seq=defs.setdefault(def_key,{})
        scores={}
        for tag in TAGS:
            data=slice_cases(tag,stem,d,s,methods,seq)
            if data:scores[tag]=data
        if scores:views[label]=dict(defs=def_key,domain=d,stem=stem,scores=scores)
    defs={k:[v[i] for i in range(len(v))] for k,v in defs.items() if v}
    prof={}
    for r in read('head_profiles.csv'):
        t=r['tag'];spec=json.loads((D/f'{t}_selected.json').read_bytes())
        top=spec['other_top1'][0]
        heads=sorted(read(f'{t}_scan.csv'),key=lambda x:(int(x['layer']),int(x['head'])))
        assert len(heads)==spec['head_count']*spec['block_count']
        arr=[[round(float(h[k]),5) for k in ['other','own','other_rank','own_rank']] for h in heads]
        stats={key:round(float(v),5) for key,v in r.items() if key not in ('site','tag')}
        n=sum(1 for a in read('flip_details.csv') if a['tag']==t)
        counts={k:[0,0] for k in ['00','01','10','11']}
        for a in read(f'{t}_behavior.csv'):
            if (a['split'],a['domain'],a['mode'])!=('test','color','base'):continue
            cell=counts[a['own']+a['ab'[1-int(a['q'])]]]
            cell[0]+=int(a['own']!=a['choice']);cell[1]+=1
        prof[t]=dict(site=r['site'],top=top,data=arr,h=spec['head_count'],layers=spec['block_count'],stats=stats,flips=n,err=counts)
    tables={}
    allowed=set(METHODS)
    for src in ['native_holdout','binding','edge','edge_text','preference','rules','space_behavior','dialogue','retrieval',
                'corrections','corrections_route','generate','unprompted','transfer','hybrid','gates','precision','sites',
                'relay_new','gate_text','free_cal','edge_variants','writer']:
        grouped=defaultdict(dict)
        for tag in [*TAGS,'q15nf4','q3nf4','q7']:
            path=D/f'{tag}_{src}_stats.csv'
            if not path.is_file():continue
            for r in read(path):
                if r['mode'] not in allowed or r['metric'] not in ['acc','both','robust','local','free_acc','delta_robust']:continue
                key=(tag,r['domain'],r['lang'],r['split'],r['mode'],int(r['n_story']))
                t=[float(r[k]) for k in ('mean','lo','hi')]
                grouped[key][r['metric']]=[round(x,6) if math.isfinite(x) else None for x in t]
        if grouped:tables[src]=[list(k)+[v] for k,v in grouped.items()]
    kp=D/'korean_metrics.csv'
    if kp.exists():
        names={'raw':'원래 큰 쪽','route':'소유자 제공','reverse':'상대쪽','meanq':'평균 질의 부호',
               'uniform':'반반','base':'원래 비율','focus':'해당 기록만'}
        values=[]
        for r in read(kp.name):
            if r['score']!='vocab':continue
            key=r['mode'];id_='ko_'+key
            METHODS[id_]=('하한 · ' if key.startswith('up_') else '')+names[key.removeprefix('up_')]
            if key=='base':id_='base'
            cells={f:[float(r[f]),None,None] for f in ['acc','both','robust','local']}
            if key!='base':cells['delta_robust']=[float(r[f]) for f in ['delta','lo','hi']]
            values.append([r['tag'],'wos_pair','ko',r['split'],id_,64,cells])
        tables['korean']=values
    bind=next(v for v in views.values() if v['stem']=='binding')
    traces={}
    for tag in TAGS:
        seq=[None]*(len(defs['binding'])*8)
        demo=None
        for r in read(f'{tag}_binding_trace.csv'):
            if r['score']!='1':continue
            s,a,b,q,o=(int(r[k]) for k in ['story','a','b','q','order'])
            ix=8*s+4*a+2*b+q
            assert int(defs['binding'][s][6])==o and seq[ix] is None
            ar=[float(r[k]) for k in ('mass1','mass2','t','p','m','paired','raw')]
            assert abs(math.log(ar[0]/ar[1])-ar[2])<.0003
            seq[ix]=[round(v,9) for v in ar]
            scores=bind['scores'][tag]
            if (demo is None and a!=b and int(scores['base']['c'][ix])!=(a,b)[q] and
                int(scores['query_hard']['c'][ix])==(a,b)[q] and ar[5]!=ar[6]):
                demo=[s,a,b]
        assert all(seq)
        traces[tag]={'seq':seq,'demo':demo or [0,1,0]}
    pref={}
    view=next(v for v in views.values() if v['stem']=='preference')
    for tag in ['g2','q15']:
        seq=[None]*(len(defs['pref'])*8)
        for r in read(f'{tag}_preference_trace.csv'):
            if r['split']!='pref' or r['score']!='1':continue
            s,a,b,q,o=(int(r[k]) for k in ['story','a','b','q','order'])
            ix=8*s+4*a+2*b+q
            assert int(defs['pref'][s][6])==o and seq[ix] is None
            z={k:float(r[k]) for k in ('logodds','meanq','lexicon','constant','paired','fixed','drop_k','drop_q','mix','all_p')}
            assert abs(z['all_p']-sum(z[k] for k in ['fixed','drop_q','drop_k','mix']))<.001
            seq[ix]=z
        assert all(seq) and all(abs((seq[k]['logodds']+seq[k+1]['logodds'])/2-seq[k]['paired'])<.0001 for k in range(0,len(seq),2))
        pref[tag]=seq
        assert all(len(s['c'])==len(seq) for s in view['scores'][tag].values())
    hold=pack_withhold()
    return dict(trace=traces,pref=pref,decoded=pack(),offset=offset_view(),mass=pack_mass(),grid=pack_grid(),branches=pack_source(),four=pack_four(),withhold=hold,sites=pack_sites(hold),roles=pack_roles(),words=word_view.pack(),bits=bit_view.pack(),boundary=boundary_view.pack(),forms=pack_forms(),rewrite=pack_rewrites(),names={**TAGS,'q15nf4':'Qwen 1.5B NF4','q3nf4':'Qwen 3B NF4','q7':'Qwen 7B NF4'},
                methods=METHODS,defs=defs,views=views,heads=prof,tables=tables)
if __name__=='__main__':
    data=generate()
    src=(ROOT/'scripts/explorer_template.html').read_text(encoding='utf8')
    src=bit_view.include(word_view.include(boundary_view.include_boundary(include_roles(src))))
    assert src.count('@@DATA@@')==1
    raw=json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('</','<\\/')
    OUT.write_text(src.replace('@@DATA@@',raw),encoding='utf8',newline='\n')
    print(OUT,OUT.stat().st_size,list(data['views']),len(data['tables']))
