"""Readout invariances, prompt identity and repair counts for the single-question intervention."""
import argparse,csv,hashlib,json,math
from collections import Counter,defaultdict
from itertools import combinations,product
from stage2_audit import D,ROOT,read,save
from carry_stats import TAGS,TASKS,GROUPS,WORDS,identity,location,gold,free_answer,vector
from edit_scope import statuses,edges

LAST=('late','meanq','carry','roll','route')
SYN={'taxi':'cab','backpack':'rucksack','sweater':'jumper','trash can':'rubbish bin','pants':'trousers',
     'cell phone':'mobile phone','sneakers':'trainers','flashlight':'torch','faucet':'tap','purse':'handbag',
     'mailbox':'postbox','suitcase':'valise'}

def reconstruct(trace,names):
    s=int(trace['story']);q=int(trace['q'])
    vals=[WORDS[int(i)] for i in trace['colors']]
    group,reverse=map(int,trace['frame'])
    prompt=['Each object has its own paint decision. An accepted change uses the proposed color. A rejected change leaves the original color.']
    facts=[]
    for u in range(4):
        obj=names[s,u]
        first=f'The original color of the {obj} was {vals[2*u]}.'
        next_=f'The proposed color of the {obj} is {vals[2*u+1]}.'
        facts.append([next_,first] if reverse else [first,next_])
    if not group:facts=list(zip(*facts))
    prompt.extend(sentence for lst in facts for sentence in lst)
    for idx in map(int,trace['order']):
        obj=names[s,idx]
        word='accepted' if trace['status'][idx]=='1' else 'rejected'
        if trace['group']=='alias':obj=SYN[obj]
        prompt.append(f'Change for the {obj}: {word}.')
    return '\n'.join([*prompt,f"What is the final color of the {names[s,q]}? Give only the color."])

def dated_prefix(text,day):
    # Independent reconstruction. Edit only the default assistant metadata,
    # never the user text. The stored digest still needs to match exactly.
    lines=text.splitlines(keepends=True)
    hits=[i for i,v in enumerate(lines) if v.startswith("Today's Date: ")]
    assert hits==[1] and '<|start_of_role|>system' in lines[0]
    assert day in (13,14)
    lines[1]=f"Today's Date: December {day}, 2026.\n"
    return ''.join(lines)

def check_prompts(tag,task,tr,tok,*,day=None):
    names={(s,q):r['name'] for (_,s,x,q),r in tr.items()}
    assert len(names)==192 and set(names.values())==set(SYN)
    suffix='The final color is' if task=='fixed' else ''
    rows=list(tr.values())
    # Build the chat text independently from stored metadata and local tokenizer files.
    for u in range(0,len(rows),96):
        part=rows[u:u+96]
        inputs=[tok.apply_chat_template([dict(role='user',content=reconstruct(r,names))],
                                        tokenize=False,add_generation_prompt=True)+suffix for r in part]
        if tag=='g2':
            inputs=[dated_prefix(p,day if day is not None else (13 if task=='fixed' else 14)) for p in inputs]
        for r,seq in zip(part,tok(inputs,add_special_tokens=False)['input_ids'],strict=True):
            assert len(seq)==int(r['n_input'])
            assert hashlib.sha256(' '.join(map(str,seq)).encode()).hexdigest()[:24]==r['input_sha']
            for i,k in enumerate(r['order']):
                id_=seq[int(r['pos'+str(i)])]
                assert id_==int(r['tok'+str(i)])
                assert tok.decode([id_]).strip()==('accepted' if r['status'][int(k)]=='1' else 'rejected')

def repair_marks(got):
    sig=Counter()
    for b,c,r in got:
        if b:sig['both_loss' if not c and not r else 'exact_loss' if not r else 'carry_loss' if not c else 'safe']+=1
        else:sig['both_fix' if c and r else 'exact_fix' if r else 'carry_fix' if c else 'neither']+=1
    return {k:sig[k] for k in ('both_fix','exact_fix','carry_fix','neither','both_loss','exact_loss','carry_loss','safe')}

def run(tag,task,tokenizer=None):
    name=f'{tag}_carry_{task}'
    tr={identity(r):r for r in read(name+'_trace.csv')}
    assert len(tr)==6144
    if tokenizer:check_prompts(tag,task,tr,tokenizer)
    eos=None
    if tokenizer and task=='free':
        v=json.loads((ROOT/'models'/tag/'generation_config.json').read_bytes())['eos_token_id']
        eos=set([v] if isinstance(v,int) else v)
    raw=defaultdict(dict)
    with (D/(name+'.csv')).open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            m=r['mode']
            if task=='free' and tokenizer:
                ids,text=free_answer(r)
                assert int(ids[-1] in eos)==int(r['stopped']) and not eos.intersection(ids[:-1])
                assert text==tokenizer.decode(ids[:int(r['length'])],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            if m not in ('base',*LAST):continue
            k=identity(r)
            output=r['ids'] if task=='free' else tuple(vector(r,'z',8))
            raw[k][m]=(int(r['choice']),output)
    assert set(raw)==set(tr) and all(len(a)==6 for a in raw.values())
    checks=[];by_method=[];repaired=[]
    reference={(r['group'],r['method']):r for r in read('carry_summary.csv') if r['tag']==tag and r['task']==task and r['metric']=='choice'}
    for g in GROUPS:
        meta=dict(tag=tag,task=task,group=g)
        flags={};inputs={k:r for k,r in tr.items() if k[0]==g}
        for a,b in combinations(LAST,2):
            rows=[(raw[k][a],raw[k][b]) for k,r in inputs.items() if location(r,a)==location(r,b)]
            errors=sum(x[0]!=y[0] for x,y in rows)
            changes=sum(x[1]!=y[1] for x,y in rows)
            assert 0<=errors<=changes<=len(rows)
            by_method.append(dict(**meta,a=a,b=b,n=len(rows),reading_diff=changes,choice_diff=errors))
        for k,r in inputs.items():
            _,s,x,q=k
            flags[s,x,q]=tuple(raw[k][m][0]==gold(r) for m in ['base','carry','route'])
        bundles=[]
        for s in range(48):
            good={x:tuple(map(all,zip(*(flags[s,x,q] for q in range(4))))) for x in statuses(4)}
            for x,y,_ in edges(4):bundles.append(tuple(a and b for a,b in zip(good[x],good[y])))
        for scale,seq in [('answer',list(flags.values())),('edit',bundles)]:
            a=repair_marks(seq)
            assert sum(a.values())==len(seq)==(3072 if scale=='answer' else 1536)
            for m,w in [('carry','carry'),('route','exact')]:
                ref=reference[g,m]
                assert int(ref['fix' if scale=='answer' else 'added'])==a['both_fix']+a[w+'_fix']
                assert int(ref['harm' if scale=='answer' else 'lost'])==a['both_loss']+a[w+'_loss']
            repaired.append(dict(**meta,unit=scale,n=len(seq),**a))
        subset=[r for r in by_method if r['group']==g]
        checks.append(dict(**meta,n=len(flags),matched=sum(r['n'] for r in subset),
                           reading_diff=sum(r['reading_diff'] for r in subset),
                           choice_diff=sum(r['choice_diff'] for r in subset)))
    print(name,[(r['group'],r['matched'],r['reading_diff'],r['choice_diff']) for r in checks],flush=True)
    return checks,by_method,repaired

def check():
    both=repair_marks(list(product([False,True],repeat=3)))
    assert len(both)==8 and set(both.values())=={1}
    assert repair_marks([(True,False,True)])['carry_loss']==1
    assert repair_marks([(False,False,True)])['exact_fix']==1
    print('All eight joint outcomes checked.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--tokens',action='store_true')
    args=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    check()
    if not args.check:
        output=[[],[],[]]
        for t in TAGS:
            tok=None
            if args.tokens:
                from transformers import AutoTokenizer
                tok=AutoTokenizer.from_pretrained(ROOT/'models'/t,local_files_only=True)
            for which in TASKS:
                for dst,src in zip(output,run(t,which,tok)):dst.extend(src)
        assert list(map(len,output))==[8,80,16]
        for name,rows in zip(['carry_matches','carry_same_slot','carry_joint'],output):save(name+'.csv',rows)
        if args.tokens:print('Rebuilt all 24,576 tokenized prompts and 98,304 model replies independently.')
