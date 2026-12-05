"""Verify recorded offline training and produce summaries without using a simulator."""
import argparse, json, statistics, math, hashlib
import torch
import numpy as np
from collections import defaultdict
from pathlib import Path
from .data import ROOT, DATA, HOLDOUT, sha, read, pair, episode_map, take
from .train import dump, td, measure
from .model import Model

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='reports/main-v2-offline');ap.add_argument('--runs',nargs='+');ap.add_argument('--recompute',action='store_true');args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    pool,test,split=read();ep=episode_map(pool);test_seeds=set(map(int,test['ep_seeds']));groups=defaultdict(list);runs=[];total=0;recomputed=0;val_cache={};test_cache={}
    for run in sorted((ROOT/'runs').glob('main-v2-*')):
        if args.runs and run.name not in args.runs:continue
        if not (run/'manifest.json').exists():continue
        m=json.loads((run/'manifest.json').read_text());assert all(sha(DATA/k)==v for k,v in m['data_hashes'].items());expected=set(tuple(x) for x in m['jobs']);actual=set();recs=[]
        for f in sorted((run/'records').glob('*.json')):
            r=json.loads(f.read_text());k=(r['protocol'],r['variant'],r['augmentation'],r['fraction'],r['seed'],r['sampler'],r['identity_init'],r['hidden']);assert k in expected and k not in actual;actual.add(k)
            assert sha(run/r['checkpoint'])==r['checkpoint_sha256'];assert r['new_expert_calls']==0
            tr=set(r['train_seeds']);va=set(r['val_seeds']);assert len(tr)==r['n_train_episodes'] and len(va)==r['n_val_episodes'];assert not tr&va and not (tr|va)&test_seeds
            assert sum(ep[s][0].stop-ep[s][0].start for s in tr)==r['n_train_transitions'];assert sum(ep[s][0].stop-ep[s][0].start for s in va)==r['n_val_transitions'];hist=r['history'];assert 1<=len(hist)==r['epochs']<=30
            best=max(h['val_acc'] for h in hist);assert abs(best-r['best_val_acc'])<1e-8;assert r['best_epoch']==next(h['epoch'] for h in hist if abs(h['val_acc']-best)<1e-9)
            assert r['updates']==r['epochs']*math.ceil(r['n_train_transitions']/64)
            for h in hist:assert sum(h['episode_transforms'].values())==r['n_train_episodes']
            if r['protocol']!='id':
                rem={a['seed']:a['new'] for a in r['remaps']};assert not any(pair(rem.get(s,ep[s][1])) in HOLDOUT for s in tr);assert not any(pair(ep[s][1]) in HOLDOUT for s in va)
            if args.recompute:
                ck=torch.load(run/r['checkpoint'],map_location='cpu',weights_only=True);model=Model(**ck['model_config']);model.load_state_dict(ck['state_dict']);vocab=ck['vocab'];vk=tuple(r['val_seeds'])
                if vk not in val_cache:val_cache[vk]=td(take(pool,vk)[0],vocab)
                tk=tuple(sorted(vocab.items()))
                if tk not in test_cache:test_cache[tk]=td(test,vocab)
                val_result=measure(model,val_cache[vk],'cpu');test_result=measure(model,test_cache[tk],'cpu')
                assert abs(val_result['acc']-r['best_val_acc'])<1e-9 and abs(test_result['acc']-r['test_expert']['acc'])<1e-9,(r['tag'],val_result,test_result)
                recomputed+=1
            groups[k[:4]+k[5:]].append(r);recs.append(r['tag']);total+=1
        complete=(run/'complete.json').exists();assert not complete or actual==expected
        if complete:assert sorted(recs)==json.loads((run/'complete.json').read_text())['records']
        runs.append({'run':run.name,'records':len(actual),'expected':len(expected),'complete':complete})
    rows=[]
    for k,rs in sorted(groups.items()):
        p,v,a,f,s,i,h=k;rs=sorted(rs,key=lambda r:r['seed']);assert len({r['seed'] for r in rs})==len(rs)
        row={'protocol':p,'model':v,'augmentation':a,'fraction':f,'sampler':s,'identity':i,'hidden':h,'seeds':[r['seed'] for r in rs],'n':len(rs),'episodes':rs[0]['n_train_episodes'],'transitions':rs[0]['n_train_transitions'],'val_episodes':rs[0]['n_val_episodes']}
        for name,values in [('val',[r['best_val_acc'] for r in rs]),('test',[r['test_expert']['acc'] for r in rs]),('test_seen',[r['test_expert_seen']['acc'] for r in rs]),('test_holdout',[r['test_expert_heldout']['acc'] for r in rs]),('epochs',[r['epochs'] for r in rs]),('updates',[r['updates'] for r in rs])]:
            row[name]={'values':values,'mean':statistics.mean(values),'sd':statistics.stdev(values) if len(values)>1 else None}
        rows.append(row)
    dump(out/'audit.json',{'status':'PASS offline records only','total':total,'recomputed_checkpoint_predictions':recomputed,'runs':runs,'rows':rows,'expert_data_sha256':sha(DATA/'demos_s6n3_pool4700.npz'),'new_expert_calls':0,'simulator_replay':'NOT RUN','closed_loop':'NOT RUN'})
    print('Audited',total,'records',runs)
    print('protocol/model/aug/fraction/sampler/identity | test mean ± sd; validation mean; n')
    for r in rows:print(r['protocol'],r['model'],r['augmentation'],r['fraction'],r['sampler'],r['identity'],f"{100*r['test']['mean']:.2f} ± {100*(r['test']['sd'] or 0):.2f}; {100*r['val']['mean']:.2f}; {r['n']}")
if __name__=='__main__':main()
