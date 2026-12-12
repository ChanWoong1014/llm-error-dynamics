from itertools import product
import random
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
COLORS='red blue green yellow black white brown pink'.split()
NOUNS=['cup plate bowl box key ball bag hat'.split(),
       'shoe book cart pen bike chair bed drum'.split()]
WORDS=[['cancel','keep'],['rejected','accepted']]
def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def stories(split,n=64):
    rng=random.Random(55831+split)
    seen=set()
    for story in range(n):
        while True:
            nouns=rng.sample(NOUNS[split],2)
            vals=rng.sample(COLORS,4)
            fingerprint=tuple(sorted((nouns[i],*vals[2*i:2*i+2]) for i in range(2)))
            if fingerprint not in seen:break
        seen.add(fingerprint)
        yield story,nouns,vals

def prompt(split,nouns,vals,bits,order,query,mode):
    status=WORDS[split]
    a,b=nouns; x,y,z,w=vals
    ask=f'What is the final color of the {nouns[query]}?'
    guide=(f'We are updating two independent paint orders. For each item, keep means use the new color and cancel means use the original color.\n'
           f'Original: {a} = {x}, {b} = {z}.\nChanges: {a} to {y}, {b} to {w}.\n') if split==0 else (
           f'Two objects have proposed paint changes. Accepted changes take effect. Rejected changes leave the old color in place.\n'
           f'The {a} was {x} and is proposed to be {y}. The {b} was {z} and is proposed to be {w}.\n')
    end=' Give only the color.'
    if mode=='direct':
        return guide+''.join(f'Final color of {nouns[i]}: {vals[2*i+bits[i]]}.\n' for i in (order,1-order))+ask+end
    if mode=='early':guide+=f'You will be asked about the {nouns[query]}.\n'
    if mode=='neutral':guide+='You will be asked about one object.\n'
    return guide+''.join(f'Change for the {nouns[i]}: {status[bits[i]]}.\n' for i in (order,1-order))+ask+end

def stimuli(split,n,mode):
    rows=[]; sentences=[]
    for story,nouns,vals in stories(split,n):
        for order,q,first,last in product(range(2),repeat=4):
            bits=[0,0];bits[order]=first;bits[1-order]=last
            rows.append(dict(split=split,story=story,mode=mode,order=order,q=q,
                             first=first,last=last,own=bits[q],other=bits[1-q],
                             obj=nouns[q],other_obj=nouns[1-q],old=vals[q*2],new=vals[q*2+1],
                             other_old=vals[2-2*q],other_new=vals[3-2*q]))
            sentences.append(prompt(split,nouns,vals,bits,order,q,mode))
    return rows,sentences
