"""Local frozen decoder. No remote model code. Last non-padding token only."""
import os, time
from pathlib import Path
import numpy as np
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
from granite_context import freeze,EARLIER,LATER
class Decoder:
    def __init__(self,tag,bs=24,*,granite_day=13):
        self.tag=tag
        nf4=tag=='q7' or tag.endswith('nf4')
        p=ROOT/'models'/tag.removesuffix('nf4')
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.bs=bs
        self.t=AutoTokenizer.from_pretrained(str(p),local_files_only=True)
        self.template_hash=None
        if tag=='g2':
            if granite_day not in (13,14):raise ValueError(granite_day)
            self.template_hash=freeze(self.t,EARLIER if granite_day==13 else LATER)
        kw={}
        if nf4:
            if self.device!='cuda':raise RuntimeError('NF4 runner requires a local CUDA device')
            from transformers import BitsAndBytesConfig
            kw['quantization_config']=BitsAndBytesConfig(
                load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
            kw['device_map']={'':0}
        self.m=AutoModelForCausalLM.from_pretrained(str(p),local_files_only=True,
                use_safetensors=True,dtype=torch.float16 if self.device=='cuda' else torch.float32,
                attn_implementation='sdpa',**kw).eval()
        if not nf4:self.m.to(self.device)
        if nf4:
            assert getattr(self.m,'is_loaded_in_4bit',False)
            print('NF4 footprint', self.m.get_memory_footprint(),flush=True)
        self.layers=self.m.model.layers
        self.K=len(self.layers)
        self.start=time.time()
        print(tag,self.K,self.device,torch.__version__,flush=True)

    def token(self,word):
        ids=self.t.encode(' '+word,add_special_tokens=False)
        if len(ids)!=1: raise ValueError((word,ids))
        return ids[0]

    def encode(self,prompts,suffix='The final color is'):
        wrapper=self.t.apply_chat_template([{'role':'user','content':'[USER_PROMPT]'}],
                         tokenize=False,add_generation_prompt=True)
        seqs=[wrapper.replace('[USER_PROMPT]',p)+suffix for p in prompts]
        return self.t(seqs,add_special_tokens=False,return_attention_mask=False)['input_ids']

    @torch.inference_mode()
    def batch(self,items,ids,trace=(),swap=None,greedy=False):
        # Each intervention batch contains adjacent donor pairs (cancel,keep).
        length=[len(x) for x in items]
        n,w=len(items),max(length)
        tokens=np.zeros((n,w),dtype='int64')
        for i,x in enumerate(items): tokens[i,:len(x)]=x
        tid=torch.tensor(tokens,device=self.device)
        pos=torch.arange(n,device=self.device)
        last=torch.tensor(length,device=self.device)-1
        mask=(torch.arange(w,device=self.device)[None,:]<=last[:,None]).long()
        hooks=[]; states={}
        def tracehook(j):
            def f(mod,args):states[j]=args[0][pos,last].clone()
            return f
        for j in trace:
            if j<self.K: hooks.append(self.layers[j].register_forward_pre_hook(tracehook(j)))
        if swap is not None:
            layer,idx=swap
            at=torch.tensor(idx,device=self.device)
            def edit(h):
                v=h.clone()
                v[pos,at]=h[pos^1,at]
                return v
            def pre(mod,args):return (edit(args[0]),*args[1:])
            def post(mod,args,res):
                return (edit(res[0]),*res[1:]) if isinstance(res,tuple) else edit(res)
            if layer<self.K:hooks.append(self.layers[layer].register_forward_pre_hook(pre))
            else:hooks.append(self.layers[-1].register_forward_hook(post))
        try:
            z=self.m.model(input_ids=tid,attention_mask=mask,use_cache=False)
        finally:
            for h in hooks:h.remove()
        final=z.last_hidden_state[pos,last]
        weight=self.m.lm_head.weight[ids].float()
        logits=(final.float()@weight.T)
        if not torch.isfinite(logits).all():raise ArithmeticError('nonfinite logits')
        out={'end':logits.cpu().numpy()}
        if greedy:out['greedy']=self.m.lm_head(final).float().argmax(-1).cpu().numpy()
        for j,t in states.items():
            out[j]=(self.m.model.norm(t).float()@weight.T).cpu().numpy()
        return out

    def predict(self,prompts):
        seq=self.encode(prompts,'Answer:')
        ids=[self.token(x) for x in 'ABCD']
        ans=np.empty((len(seq),4),float)
        order=np.argsort([len(x) for x in seq])
        for start in range(0,len(seq),self.bs):
            sub=order[start:start+self.bs]
            ans[sub]=self.batch([seq[i] for i in sub],ids)['end']
        return ans
