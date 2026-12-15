"""Create a read-only review bundle for the four-object article. No model files."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import argparse,csv,hashlib,io,json,re,subprocess,sys,tempfile

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/'results'/'stage2'
OUT=ROOT/'output'
RUN=ROOT/'runs'
TARGET=OUT/'routing-evidence.zip'
READER='scripts/review_routing.py'
STAMP=(2026,12,15,0,0,0)
MANIFEST='ROUTING-SHA256.json'
SAFE=re.compile(rb'(?i)(?:jcw02|[/\\]users[/\\]|[a-z]:\\(?:dami-lab|windows)|(?:hf_|ghp_)[a-z0-9]{14,}|\.venv(?:[/\\]|$))')
META='tag cohort group story status q'.split()
TRACE=META+'order rank colors old new own early0 early1 early2 early3 early_pick send input_sha'.split()
BASE='base uniform carry'.split()
CARRY=BASE+['here','route','late','meanq','roll']
SUMMARY=['carry_tests','carry_summary','carry_lookup','purse_example']
REST=['calendar_effects','calendar_formats','withhold_scores','withhold_cost','withhold_tests',
      'format_agreement','peer_effects','peer_effect_tests','site_swap_summary','site_swap_tests',
      'linked_rescue_paths','site_margin_counts','site_margin_example','site_margin_effects',
      'site_margin_single','site_margin_cross','site_margin_policies','site_margin_toggles',
      'role_swap_locations','role_swap_scores','role_swap_tests','projection_locations',
      'projection_scores','projection_crossover','role_bounds','matched_roles','matched_roles_stories','multiplicity_detail','four_offsets','four_offsets_stories',
      'four_offsets_scale','four_offsets_single','four_offsets_witness',
      'natural_path_terms','natural_path_scores','natural_path_endpoints','natural_path_checks',
      'natural_path_term_stories','natural_path_score_stories','natural_path_endpoint_stories',
      'verdict_path_terms','verdict_path_scores','verdict_path_conditions','verdict_path_term_stories',
      'verdict_path_score_stories','verdict_path_sensitivity','verdict_path_checks','g2_verdict_path_checks','g2_verdict_path_answers',
      'g2_verdict_path_rows']


def sha(blob):return hashlib.sha256(blob).hexdigest()


def select(name,keys,keep,n):
    target=io.StringIO(newline='')
    with (DIR/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        rows=csv.DictReader(f)
        fields=[k for k in keys if k in rows.fieldnames]
        assert set(keys)-set(fields)<={'cohort','send'}
        out=csv.DictWriter(target,fields,extrasaction='ignore',lineterminator='\n')
        out.writeheader()
        count=0
        for row in rows:
            if keep and row['mode'] not in keep:continue
            out.writerow(row);count+=1
        assert count==n,(name,count,n)
    return target.getvalue().encode('utf8')


def contents(preview):
    def place(name):return 'results/stage2/'+name
    yield READER,(ROOT/READER).read_bytes()
    if not preview:yield 'scripts/matched_roles.py',(ROOT/'scripts/matched_roles.py').read_bytes()
    if not preview:yield 'scripts/role_bounds.py',(ROOT/'scripts/role_bounds.py').read_bytes()
    if not preview:yield 'scripts/natural_stats.py',(ROOT/'scripts/natural_stats.py').read_bytes()
    if not preview:yield 'scripts/site_margin.py',(ROOT/'scripts/site_margin.py').read_bytes()
    if not preview:yield 'scripts/four_offsets.py',(ROOT/'scripts/four_offsets.py').read_bytes()
    if not preview:
        yield 'scripts/check_verdict_rounding.py',(ROOT/'scripts/check_verdict_rounding.py').read_bytes()
        yield place('verdict_path_precision.json'),(DIR/'verdict_path_precision.json').read_bytes()
        yield 'scripts/verdict_stats.py',(ROOT/'scripts/verdict_stats.py').read_bytes()
        yield place('g2_verdict_path_config.json'),(DIR/'g2_verdict_path_config.json').read_bytes()
    yield 'README.md',(ROOT/'notes/routing_readme.md').read_bytes()
    for k in SUMMARY+([] if preview else REST):
        yield place(k+'.csv'),(DIR/(k+'.csv')).read_bytes()
    for tag in ['g2','q15']:
        jobs=[('carry_'+t,CARRY,6144) for t in ['fixed','free']]
        if not preview and tag=='g2':
            jobs.extend([('withhold_'+t,BASE+['selective'],12288) for t in ['fixed','free']])
            jobs.extend([('day'+d+'_fixed',BASE+['route'],6144) for d in ['13','14']])
        for job,policy,n in jobs:
            stem=tag+'_'+job
            extra='name late0 late1 late2 late3 massL'.split() if job.startswith('carry_') else []
            yield place(stem+'_trace.csv'),select(stem+'_trace',TRACE+extra,None,n)
            prefix='logit' if job.startswith('withhold') else 'z'
            vals=['reply','sha'] if job.endswith('_free') else [prefix+str(i) for i in range(8)]
            yield place(stem+'.csv'),select(stem,META+['mode','choice']+vals,policy,n*len(policy))
        if preview:continue
        stem=tag+'_site_swap'
        cols=['tag','story','status','q','peer']
        yield place(stem+'_features.csv'),select(stem+'_features',cols+['colors','p','pk'],None,12288)
        yield place(stem+'.csv'),select(stem,cols+['variant','choice']+['z'+str(i) for i in range(8)],None,208896)
        for suffix in ['.csv','_config.json','_checks.csv']:
            k=tag+'_natural_path'+suffix
            yield place(k),(DIR/k).read_bytes()
        k=tag+'_role_projection.csv'
        yield place(k),(DIR/k).read_bytes()
        for suffix in ['.csv','_config.json']:
            k=tag+'_role_swap'+suffix
            yield place(k),(DIR/k).read_bytes()


def write(target,preview):
    hashes={}
    def entry(z,k,body):
        assert not SAFE.search(body),k
        assert k not in hashes and not k.startswith('/') and '..' not in k and ':' not in k
        info=ZipInfo(k,date_time=STAMP);info.create_system=3
        info.external_attr=0o100644<<16
        z.writestr(info,body,compress_type=ZIP_DEFLATED,compresslevel=6)
    with ZipFile(target,'w') as z:
        for name,blob in contents(preview):
            entry(z,name,blob);hashes[name]=sha(blob)
        entry(z,MANIFEST,(json.dumps(hashes,indent=2,sort_keys=True)+'\n').encode())
    with ZipFile(target) as z:
        assert z.testzip() is None and len(z.infolist())==len(hashes)+1
        with tempfile.TemporaryDirectory(prefix='routing-review-',dir=RUN) as folder:
            z.extractall(folder)
            cmd=[sys.executable,'-I','-S','-X','utf8',READER]
            if preview:cmd+=['--only','discovery']
            subprocess.run(cmd,cwd=folder,check=True)
            if not preview:
                subprocess.run(cmd[:-1]+['scripts/four_offsets.py','--verify'],cwd=folder,check=True)
                subprocess.run(cmd[:-1]+['scripts/matched_roles.py','--verify'],cwd=folder,check=True)
                subprocess.run(cmd[:-1]+['scripts/role_bounds.py','--verify'],cwd=folder,check=True)
                subprocess.run(cmd[:-1]+['scripts/natural_stats.py','--verify'],cwd=folder,check=True)
                subprocess.run(cmd[:-1]+['scripts/verdict_stats.py','--verify'],cwd=folder,check=True)
                subprocess.run(cmd[:-1]+['scripts/check_verdict_rounding.py','--verify'],cwd=folder,check=True)
                subprocess.run(cmd[:-1]+['scripts/site_margin.py','--verify'],cwd=folder,check=True)
    return hashes


def verify():
    with ZipFile(TARGET) as z:
        ref=json.loads(z.read(MANIFEST))
        assert set(z.namelist())==set(ref)|{MANIFEST} and len(z.infolist())==len(ref)+1
        live={k:sha(b) for k,b in contents(False)}
        assert live==ref
        for name,h in ref.items():assert sha(z.read(name))==h
    return dict(routing_files=len(ref),routing_sha256=sha(TARGET.read_bytes()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preview',action='store_true')
    p.add_argument('--verify',action='store_true')
    opts=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    if opts.verify:
        print(verify());return
    RUN.mkdir(exist_ok=True)
    tmp=RUN/'routing-preview.zip'
    hashes=write(tmp,opts.preview)
    print('Reviewed',len(hashes),'files and',tmp.stat().st_size,'compressed bytes')
    if not opts.preview:tmp.replace(TARGET)


if __name__=='__main__':main()
