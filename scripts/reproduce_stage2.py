"""Serial, offline reproduction launcher for Stage 2. Default: print the plan.
The acquisition scripts are separate. No other command here retrieves data.
"""
from pathlib import Path
from argparse import ArgumentParser
import os,sys,subprocess,time,json
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results'/'stage2'
TAGS=['q15','g2','k21','s17','q3']
PHASES=['input','behavior','heads','confirm','public','path','transfer','blind','address',
        'semantic','sites','polarity','corrections','native','generation','precision','precision_format','load','wording','early','gains',
        'binding','edge','assignment','rules','preference','relay','wording_early','free_cal','korean','korean_reference','writer','source','order_cross','timing','ratio_grid','carry','rewrite','withhold','decision_mass','increment','site_swap','calendar','role_swap','role_projection','natural_path','word_cross','one_bit','verdict_path','audit']

def commands(tags,phases,small=False):
    def kind(p,script,extra=''):
        return p,[script,*extra.split()]
    def selected(phase,model,bs=16):
        batch=min(bs,8) if small else bs
        return kind(phase,'experiments/'+script+'.py',f'--tag {model} --bs {batch}'+extra)
    if 'input' in phases:
        for cmd in ['scripts/check_inputs.py','experiments/scope_data.py','experiments/scope_stats.py --self-test',
                    'experiments/dialogue.py --task check','experiments/transfer.py --kind validate',
                    'experiments/corrections.py','experiments/structured.py','experiments/load_test.py',
                    'experiments/wording.py','experiments/binding.py','experiments/early_path.py --steps check',
                    'experiments/mechanism_checks.py','experiments/matched_checks.py','experiments/assignment.py',
                    'experiments/edge.py --steps check','experiments/rules.py','experiments/preference.py',
                    'experiments/relay.py --steps check','experiments/wording_early.py','experiments/free_calibration.py',
                    'experiments/korean.py','experiments/korean_reference.py','experiments/writer.py','experiments/source_path.py','experiments/query_demo.py --check','experiments/order_cross.py','experiments/timing.py','experiments/ratio_grid.py','scripts/ratio_stats.py --check',
                    'scripts/share_exchange.py --check','experiments/precision_format.py','scripts/source_cases.py --check','scripts/edit_scope.py --check','scripts/slot_threshold.py --check',
                    'experiments/carry.py','scripts/carry_stats.py --check','scripts/wording_pairs.py --check','scripts/carry_cross.py --check','scripts/prompt_choice.py --check',
                    'experiments/rewrite.py','scripts/rewrite_stats.py --check','scripts/stem_scores.py --check',
                    'experiments/withhold.py','scripts/withhold_stats.py --check',
                    'experiments/decision_mass.py','scripts/decision_mass_stats.py --check','scripts/answer_scope.py --check','scripts/mass_scores.py --check',
                    'experiments/increment.py','scripts/increment_stats.py --check','scripts/review_grid.py --check','scripts/parity_audit.py --check','scripts/peer_effects.py --check',
                    'experiments/site_swap.py','scripts/site_swap_stats.py --check','scripts/linked_rescue.py --check','scripts/site_margin.py --check','experiments/date_check.py',
                    'experiments/role_swap.py','scripts/role_swap_stats.py --check',
                    'experiments/role_contrast.py','experiments/role_projection.py','scripts/projection_stats.py --check','scripts/role_bounds.py --check','scripts/matched_roles.py --check','scripts/four_offsets.py --check',
                    'experiments/natural_path.py','scripts/natural_stats.py --check',
                    'experiments/word_cross.py','experiments/word_encoding.py','scripts/word_cross_stats.py --check','scripts/word_order.py --check','scripts/word_receivers.py --check','experiments/one_bit.py','scripts/bit_stats.py --check',
                    'scripts/word_stress.py --check','scripts/bit_controls.py --check',
                    'experiments/verdict_path.py','scripts/verdict_stats.py --check']:
            yield 'input',cmd.split()
    for phase in PHASES[1:-1]:
        if phase not in phases:continue
        if phase=='decision_mass' and set(tags).intersection(('g2','q15')):
            yield kind(phase,'experiments/decision_mass.py','--fit')
        if phase=='precision':
            for tag,bs in [('q15nf4',24),('q3nf4',16),('q7',8)]:
                if tag.removesuffix('nf4') not in tags:continue
                yield kind(phase,'experiments/quant_scope.py',f'--tag {tag} --bs {min(8,bs) if small else bs}')
            continue
        for tag in TAGS:
            if tag not in tags:continue
            scan=dict(q15=32,s17=16).get(tag,8)
            head=dict(q15=24,s17=16).get(tag,8)
            bs=dict(q15=24,s17=24,q3=8).get(tag,16)
            extra=''
            if phase=='behavior':
                for flag in ('original','space'):
                    yield kind(phase,'experiments/scope_run.py',f'{tag} --prefix {flag} --bs {8 if small else bs}')
            elif phase=='heads':
                script='head_scan';yield selected(phase,tag,scan)
                script='head_test';yield selected(phase,tag,head)
            elif phase=='confirm':
                script='route_eval'
                extra=' --kind fast --split confirm';yield selected(phase,tag,head)
                if tag=='q15':
                    extra=' --kind fast --split test';yield selected(phase,tag,24)
                    extra=' --kind native --split confirm';yield selected(phase,tag,24)
                if tag=='g2':
                    extra=' --kind core --split confirm';yield selected(phase,tag,16)
            elif phase=='public':
                script='dialogue'
                extra=' --task dialogue';yield selected(phase,tag,bs)
                # Shorter batches avoid paging on long, byte-tokenized WoS records.
                extra=' --task retrieval';yield selected(phase,tag,dict(q15=12,s17=2,q3=4,g2=6,k21=12)[tag])
            elif phase=='path' and tag=='q3':
                script='path_trace';yield selected(phase,tag,8)
                yield kind(phase,'experiments/path_segments.py','--bs 8')
            elif phase=='transfer':
                script='transfer';yield selected(phase,tag,bs)
            elif phase=='blind' and tag in ['q15','g2']:
                script='route_eval';extra=' --kind compare --split blind';yield selected(phase,tag,bs)
                script='gates';extra=' --train-bs '+str(24 if tag=='q15' and not small else 8)
                yield selected(phase,tag,bs)
            elif phase=='address':
                # Requires two verdict orders with all eight responses in one batch.
                yield kind(phase,'experiments/address.py',f'--tag {tag} --bs 16')
            elif phase=='semantic':
                script='semantic';yield selected(phase,tag,bs)
            elif phase=='sites':
                script='select_sites';yield selected(phase,tag,min(head,16))
            elif phase=='polarity':
                script='polarity';yield selected(phase,tag,8 if tag=='s17' else bs)
            elif phase=='corrections':
                script='corrections';yield selected(phase,tag,min(head,16))
                script='structured';yield selected(phase,tag,min(6 if tag=='q3' else 16 if tag=='s17' else 24,bs))
            elif phase=='native' and tag in ('q15','g2'):
                script='native_holdout';yield selected(phase,tag,bs)
            elif phase=='generation':
                for script in ('unprompted','generated'):yield selected(phase,tag,bs)
            elif phase=='precision_format' and tag=='q15':
                yield kind(phase,'experiments/precision_format.py',f'--bs {8 if small else 24} --execute')
            elif phase=='load':
                script='load_test';yield selected(phase,tag,min(16 if tag=='s17' else 24,bs))
            elif phase=='wording' and tag in ['q15','g2','q3']:
                script='wording';yield selected(phase,tag,bs)
            elif phase=='early' and tag=='q3':
                yield kind(phase,'experiments/early_path.py','--bs 8')
            elif phase=='binding':
                yield kind(phase,'experiments/binding.py',f'--tag {tag}')
            elif phase=='edge' and tag=='q3':
                for steps in ('core','variants generate'):
                    yield kind(phase,'experiments/edge.py',f'--bs {8 if small else 16} --steps {steps}')
            elif phase=='assignment':
                script='assignment';yield selected(phase,tag,16 if tag=='q3' else bs)
            elif phase=='rules' and tag in ('q15','g2','k21'):
                script='rules';yield selected(phase,tag,bs)
            elif phase=='preference' and tag in ('g2','q15'):
                yield kind(phase,'experiments/preference.py',f'--tag {tag}')
            elif phase=='relay' and tag=='q3':
                yield kind(phase,'experiments/relay.py',f'--bs {8 if small else 16} --steps relay_ref relay_new')
            elif phase=='wording_early' and tag=='q3':
                yield kind(phase,'experiments/wording_early.py',f'--bs {8 if small else 16} --execute')
            elif phase=='free_cal' and tag in ('g2','q15'):
                yield kind(phase,'experiments/free_calibration.py',f'--tag {tag} --bs 16')
                yield kind(phase,'experiments/query_demo.py',f'--tag {tag} --verify')
            elif phase=='korean' and tag in ('g2','q15','k21'):
                yield kind(phase,'experiments/korean.py',f'--tag {tag} --bs 16')
            elif phase=='korean_reference' and tag in ('g2','q15','k21'):
                yield kind(phase,'experiments/korean_reference.py',f'--tag {tag}')
                if tag=='g2':
                    yield kind(phase,'experiments/kref_replay.py','--probe')
                    yield kind(phase,'experiments/kref_replay.py','--paired')
            elif phase=='writer' and tag in ('g2','q15'):
                yield kind(phase,'experiments/writer.py',f'--tag {tag}')
            elif phase=='ratio_grid' and tag in ('g2','q15'):
                yield kind(phase,'experiments/ratio_grid.py',f'--tag {tag}')
            elif phase=='rewrite' and tag in ('g2','q15'):
                for task in ('fixed','free'):
                    yield kind(phase,'experiments/rewrite.py',f'--tag {tag} --task {task}')
            elif phase=='role_swap' and tag in ('q15','g2'):
                yield kind(phase,'experiments/role_swap.py',f'--tag {tag} --resume')
            elif phase=='word_cross' and tag in ('q15','g2'):
                yield kind(phase,'experiments/word_cross.py',f'--tag {tag} --resume')
            elif phase=='one_bit' and tag in ('q15','g2'):
                yield kind(phase,'experiments/one_bit.py',f'--tag {tag} --resume')
            elif phase=='verdict_path' and tag=='g2':
                yield kind(phase,'experiments/verdict_path.py','--execute --resume')
            elif phase=='natural_path' and tag in ('q15','g2'):
                yield kind(phase,'experiments/natural_path.py',f'--tag {tag} --resume')
            elif phase=='role_projection' and tag in ('q15','g2'):
                yield kind(phase,'experiments/role_projection.py',f'--tag {tag} --resume')
            elif phase=='calendar' and tag=='g2':
                yield kind(phase,'experiments/date_check.py','--run --resume')
            elif phase=='site_swap' and tag in ('q15','g2'):
                yield kind(phase,'experiments/site_swap.py',f'--tag {tag} --resume')
            elif phase=='increment' and tag=='q15':
                for task in ('fixed','free'):
                    yield kind(phase,'experiments/increment.py',f'--task {task} --bs {8 if small else 16}')
            elif phase=='decision_mass' and tag in ('g2','q15'):
                for task in ('fixed','free'):
                    yield kind(phase,'experiments/decision_mass.py',f'--tag {tag} --task {task} --bs {8 if small else 16}')
            elif phase=='withhold' and tag=='g2':
                for task in ('fixed','free'):
                    yield kind(phase,'experiments/withhold.py',f'--task {task} --bs {8 if small else 16}')
            elif phase=='carry' and tag in ('g2','q15'):
                for task in ('fixed','free'):
                    yield kind(phase,'experiments/carry.py',f'--tag {tag} --task {task} --bs {8 if small else 16}')
            elif phase=='source' and tag in ('g2','q15'):
                yield kind(phase,'experiments/source_path.py',f'--tag {tag} --bs 8')
            elif phase=='order_cross' and tag=='q3':
                yield kind(phase,'experiments/order_cross.py',f'--bs {8 if small else 16} --execute')
            elif phase=='timing' and tag=='q15':
                yield kind(phase,'experiments/timing.py','--bs 16 --execute')
            elif phase=='gains' and tag in ('q15','g2'):
                script='gate_followup';extra=' --gen-bs '+str(bs);yield selected(phase,tag,head)
    if 'audit' in phases:
        yield kind('audit','experiments/word_encoding.py','--scores')
        for script in ('stage2_audit','head_audit','flip_audit','margins','study_audit','factor_checks',
                       'output_checks','precision_pair','precision_format_stats','pair_lookup','binding_stats','edge_stats','assignment_stats','edit_scope','rule_stats',
                       'preference_stats','preference_extra','relay_stats','wording_early_stats','stem_scores','wording_pairs','prompt_choice','free_calibration_stats',
                       'korean_stats','kref_stats','writer_stats','offset_stats','source_stats','source_cases','uniform_stats','order_stats','timing_stats','repair_stats','form_audit','common_choice','ratio_stats','share_exchange','slot_threshold','carry_stats','carry_cross','rewrite_stats','rewrite_contrast','withhold_stats','four_offsets','decision_mass_stats','answer_scope','mass_scores','increment_stats','parity_audit','peer_effects','site_swap_stats','linked_rescue','site_margin','word_cross_stats','word_order','word_receivers','bit_stats','word_stress','bit_controls','role_swap_stats','projection_stats','role_bounds','matched_roles','natural_stats','verdict_stats','purse_case','check_context','multiplicity','review_routing','joint_geometry','population_audit','build_explorer','review_exact','review_grid','paper_results','guide'):
            flags='--save' if script=='common_choice' else '--cross-check --save' if script=='review_exact' else '--decode --save' if script=='review_grid' else (
                  '--tokens' if script in ('carry_cross','withhold_stats') else
                  '--decode' if script in ('carry_stats','decision_mass_stats') else '')
            yield kind('audit','scripts/'+script+'.py',flags)

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',choices=TAGS+['q7'],default=TAGS+['q7'])
    p.add_argument('--phases',nargs='+',choices=PHASES,default=PHASES)
    p.add_argument('--small',action='store_true',help='smaller compatible batches, same test size')
    p.add_argument('--execute',action='store_true',help='write over the selected phase results in this checkout')
    args=p.parse_args()
    plan=list(commands(args.models,args.phases,args.small))
    if args.execute:
        assert __debug__,'Assertions must be enabled for the audit'
        assert (ROOT/'cache'/'arc_easy_advice.json').is_file() or 'blind' not in args.phases
        assert all((ROOT/cmd[0]).is_file() for _,cmd in plan)
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    for i,(stage,cmd) in enumerate(plan,1):
        print(f'{i:03d}/{len(plan)} {stage:12}',*cmd,flush=True)
        if not args.execute:continue
        t=time.monotonic()
        r=subprocess.run([sys.executable,'-X','utf8','-u',*cmd],cwd=ROOT,env=env)
        (ROOT/'runs').mkdir(exist_ok=True)
        with (ROOT/'runs'/'reproduce.jsonl').open('a',encoding='utf8') as f:
            print(json.dumps(dict(phase=stage,cmd=cmd,seconds=round(time.monotonic()-t,1),exit_code=r.returncode)),file=f)
        r.check_returncode()
if __name__=='__main__':main()
