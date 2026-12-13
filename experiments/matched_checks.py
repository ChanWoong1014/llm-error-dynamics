"""Fast local CPU integration tests on all five tokenizer families."""
import torch
torch.set_num_threads(2)
torch.manual_seed(91230)
from mechanism_checks import tiny
import binding,assignment
from itertools import islice
with torch.inference_mode():
 for name in ['q15','g2','k21','q3','s17']:
  m=tiny(name)
  x=list(islice(binding.inputs(),16))
  r,a,c=binding.batch(m,x,2,1)
  for k in range(2,5):
   x=list(islice(assignment.scenarios(k),k*2))
   z,tr,ch=assignment.calculate(m,x,'load',k,[3,2],[[0,3],[1,1],[2,1]])
   assert len(z)==len(x)*12
  assert ch["n_diff"]==0 and len(r)==120 and len(a)==16
  print(name,len(r),len(a),c['max_identity_error'],ch['n_diff'])
