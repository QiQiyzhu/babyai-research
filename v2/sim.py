"""MiniGrid integration for main-v2. No expert bot or new expert trajectories.
Requires the original simulator version. Run replay checks before claiming
augmentation is simulator-validated. Evaluator never exposes full map to policy.
"""
from __future__ import annotations
import argparse,contextlib,copy,hashlib,io,itertools,json,os,statistics,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
try:
    import gymnasium as gym
    import minigrid
    from minigrid.core.grid import Grid
    from minigrid.core.world_object import Key,Ball,Box
    from minigrid.envs.babyai.core.verifier import Instr,GoToInstr,ObjDesc
except ModuleNotFoundError as e:
    raise SystemExit(f'Missing simulator dependency: {e}. Install gymnasium==1.4.0 and minigrid==3.3.0; no simulated scores generated.') from e
from .data import ROOT,DATA,COLORS,TYPES,HOLDOUT,ALL,pair,read,episode_map,maps,transform,sha
from .model import Model,encode_missions,preprocess_images
from .train import dump
ENV={f's{s}n{n}':(f'BabyAI-GoToLocalS{s}N{n}-v0',{}) for s,n in [(6,3),(6,4),(7,4),(8,3),(8,6),(8,7)]}
ENV['s7n3']=('BabyAI-GoToLocalS7N4-v0',{'num_dists':3})
VEC=((1,0),(0,1),(-1,0),(0,-1))

def new_env(name):
    eid,kw=ENV[name];return gym.make(eid,disable_env_checker=True,**kw)

def reset(env,seed):
    with contextlib.redirect_stdout(io.StringIO()):obs,_=env.reset(seed=int(seed))
    return obs

def key_layout(u):
    """Canonical D4 occupancy+start pose key. Ignores type/color and target.
    Group mirror/rotation-equivalent geometry in a single split.
    Full grid used only in dataset audit/selection and evaluation metadata.
    """
    n=u.grid.width;assert n==u.grid.height
    occupied=[(x,y) for x in range(n) for y in range(n) if (o:=u.grid.get(x,y)) is not None and o.type in TYPES]
    ax,ay=map(int,u.agent_pos);dx,dy=VEC[int(u.agent_dir)];forms=[]
    for refl in (False,True):
        for rot in range(4):
            def tr(x,y,vec=False):
                b=0 if vec else n-1
                if refl:x=b-x
                for _ in range(rot):x,y=b-y,x
                return x,y
            forms.append((tuple(sorted(tr(x,y) for x,y in occupied)),tr(ax,ay),tr(dx,dy,True)))
    return hashlib.sha256(repr((n,min(forms))).encode()).hexdigest()

def set_goal(u,goal):
    c,t=goal;u.instrs=GoToInstr(ObjDesc(t,c));u.surface=u.instrs.surface(u);u.mission=u.surface;u.instrs.reset_verifier(u);return u.gen_obs()

def goal_pairs(u):
    return Counter((o.color,o.type) for x in range(u.grid.width) for y in range(u.grid.height) if (o:=u.grid.get(x,y)) is not None and o.type in TYPES)

def check_original(obs,p,sl,m):
    assert obs['mission']==m and int(obs['direction'])==int(p['dirs'][sl.start]) and np.array_equal(obs['image'],p['images'][sl.start]),'Original observation differs from frozen dataset/version'

def make_geometry_protocol(out,limit=100000):
    out=Path(out);assert not out.exists(),'Use a new output path';p,t,s=read();ep=episode_map(p);et=episode_map(t);env=new_env('s6n3');groups=defaultdict(list);source_layout={}
    for i in p['ep_seeds']:
        i=int(i);obs=reset(env,i);sl,m=ep[i];check_original(obs,p,sl,m);h=key_layout(env.unwrapped);source_layout[i]=h;groups[h].append(i)
    # Exact 500 validation episodes from whole geometry groups containing only seen targets.
    eligible=[sorted(g) for g in groups.values() if all(pair(ep[i][1]) not in HOLDOUT for i in g)]
    rng=np.random.default_rng(3225);rng.shuffle(eligible);dp={0:()}
    for j,g in enumerate(eligible):
        for n,seq in list(dp.items()):
            k=n+len(g)
            if k<=500 and k not in dp:dp[k]=seq+(j,)
        if 500 in dp:break
    assert 500 in dp,'Cannot obtain exact disjoint validation split; do not silently relax'
    val=sorted(i for j in dp[500] for i in eligible[j]);train=sorted(set(ep)-set(val));assert len(train)==4200 and len(val)==500
    order=np.array(train);np.random.default_rng(2026).shuffle(order)
    assert not {source_layout[i] for i in train}&{source_layout[i] for i in val}
    expert_layout=set()
    for i in t['ep_seeds']:
        i=int(i);obs=reset(env,i);sl,m=et[i];check_original(obs,t,sl,m);expert_layout.add(key_layout(env.unwrapped))
    used=set(source_layout.values())|expert_layout;ood=[];counts=Counter();seen_match=[];seen_goals=[]
    for seed in range(4200000,4200000+limit):
        obs=reset(env,seed);m=obs['mission'];q=pair(m);u=env.unwrapped
        if q not in HOLDOUT or counts[q]>=100:continue
        h=key_layout(u)
        if h in used:continue
        # Keep the selection entirely model-independent; geometry uniqueness includes prior source scenes.
        candidates=sorted(x for x,n in goal_pairs(u).items() if n==1 and x not in HOLDOUT)
        if not candidates:continue
        other=candidates[int(np.random.default_rng(seed+13).integers(len(candidates)))];counts[q]+=1;used.add(h)
        ood.append({'seed':seed,'mission':m,'target':list(q),'geometry':h,'seen_target':list(other)})
        if len(ood)==300:break
    assert len(ood)==300,f'Only {len(ood)} balanced geometry-disjoint OOD scenes; do not relax silently'
    seq=[];seq_seen=set();used_seq=used.copy()
    for seed in range(5200000,5200000+limit):
        obs=reset(env,seed);u=env.unwrapped;h=key_layout(u)
        if h in used_seq:continue
        cands=sorted(q for q,n in goal_pairs(u).items() if n==1)
        if len(cands)<3:continue
        np.random.default_rng(seed+19).shuffle(cands);seq.append({'seed':seed,'targets':[list(x) for x in cands[:3]],'geometry':h});used_seq.add(h)
        if len(seq)==300:break
    assert len(seq)==300,f'Only {len(seq)} distinct sequence geometries'
    old_overlap=len({source_layout[i] for i in s['train_seeds']}&{source_layout[i] for i in s['val_seeds']})
    new={**s,'train_seeds':train,'train_order':order.tolist(),'val_seeds':val,'geometry_policy':'D4 canonical full occupancy+start pose, seed-group split; val only allowed target pairs','holdout':[list(x) for x in sorted(HOLDOUT)],'source_layout_hashes':{str(k):v for k,v in source_layout.items()},'ood_scenes':ood,'sequence_scenes':seq,'old_train_val_geometry_overlap':old_overlap,'test_expert_geometry_overlap':len(expert_layout&{source_layout[i] for i in train}),'new_expert_calls':0,'simulator':minigrid.__version__ if hasattr(minigrid,'__version__') else 'unknown'}
    dump(out,new);env.close();print('geometry split:',len(train),len(val),'OOD:',len(ood),'sequence:',len(seq),'old val overlap:',old_overlap,flush=True)

def transform_world(u,cp,tp,mirror,mission):
    g=Grid(u.grid.width,u.grid.height);classes={'key':Key,'ball':Ball,'box':Box};n=u.grid.width
    for x in range(n):
        for y in range(n):
            o=u.grid.get(x,y)
            if o is None:continue
            nx=n-1-x if mirror else x;ny=y
            if o.type in TYPES:
                assert o.type!='box' or o.contains is None
                q=classes[TYPES[int(tp[TYPES.index(o.type)])]](COLORS[int(cp[COLORS.index(o.color)])])
            else:q=copy.deepcopy(o)
            q.init_pos=(nx,ny);q.cur_pos=(nx,ny);g.set(nx,ny,q)
    u.grid=g
    if mirror:u.agent_pos=(n-1-int(u.agent_pos[0]),int(u.agent_pos[1]));u.agent_dir=(2-int(u.agent_dir))%4
    obs=set_goal(u,pair(mission));assert obs['mission']==mission
    return obs

def replay_one(env,seed,p,sl,m,cp,tp,mirror):
    obs=reset(env,seed);check_original(obs,p,sl,m)
    a,d,y,new=transform(p['images'][sl],p['dirs'][sl],p['acts'][sl],m,cp,tp,mirror)
    obs=transform_world(env.unwrapped,cp,tp,mirror,new)
    for k,act in enumerate(y):
        assert np.array_equal(obs['image'],a[k]) and int(obs['direction'])==int(d[k]) and obs['mission']==new,(seed,k,'obs mismatch')
        obs,r,term,trunc,_=env.step(int(act))
        if k<len(y)-1:assert not term and not trunc,(seed,k,'early end')
        else:assert term and r>0,(seed,k,'not successful')

def replay_audit(out,split=None,n=None):
    p,t,s=read();s=json.loads(Path(split).read_text()) if split else s;ep=episode_map(p);env=new_env('s6n3');rng=np.random.default_rng(3201);seeds=s['train_order'][:n] if n else s['train_order'];count=0
    for i,seed in enumerate(seeds):
        sl,m=ep[seed];cp,tp=maps(rng,m,True,True)
        replay_one(env,seed,p,sl,m,np.arange(6),np.arange(3),False)
        replay_one(env,seed,p,sl,m,cp,tp,True)
        if pair(m) in HOLDOUT:
            cp,tp=maps(np.random.default_rng(83100+int(seed)),m,True,True,ALL-HOLDOUT);replay_one(env,seed,p,sl,m,cp,tp,False)
        count+=1
        if count%500==0:print('replay audited',count,flush=True)
    env.close();dump(out,{'status':'PASS','episodes':count,'complete':count==len(s['train_order']),'split_sha256':sha(split or DATA/'splits.json'),'new_expert_calls':0,'source_hash':sha(DATA/'demos_s6n3_pool4700.npz'),'checks':'original replay, combined D4 reflection+color+type, forced holdout remaps; observations and positive-reward termination'})

def policy(model,vocab,obs,mission,device,head_mission=None):
    with torch.no_grad():
        x=preprocess_images(obs['image'][None]).to(device);d=torch.tensor([int(obs['direction'])],device=device);m=torch.from_numpy(encode_missions([mission],vocab)).to(device)
        if head_mission is None:z=model(x,m,d)
        else:
            assert model.variant=='film';l=model.encode_language(m);lh=model.encode_language(torch.from_numpy(encode_missions([head_mission],vocab)).to(device));h=torch.relu(model.conv1(x));h=torch.relu(model._film(model.film2,model.conv2(h),l));h=torch.relu(model._film(model.film3,model.conv3(h),l));z=model.head(torch.cat([model.proj(h),lh,torch.nn.functional.one_hot(d,4).float()],-1))
        return z[0].detach().cpu().numpy()

def visible(obs,q):
    c,t=q;a=obs['image'];return bool(np.any((a[...,0]==5+TYPES.index(t))&(a[...,1]==COLORS.index(c))))
def local_front(obs):
    a=obs['image'];t,c,_=map(int,a[a.shape[0]//2,a.shape[1]-2]);return (COLORS[c],TYPES[t-5]) if t in (5,6,7) and c in range(6) else None

def ground_front(u):
    o=u.grid.get(*map(int,u.front_pos));return (o.color,o.type) if o is not None and o.type in TYPES else None

def obskey(obs,mission):return hashlib.sha256(obs['image'].tobytes()+bytes([int(obs['direction'])])+mission.encode()).hexdigest()

class OrderedGoTo(Instr):
    """Independent environment verifier: exact order, no hidden coordinates provided to policy."""
    def __init__(self,goals):self.goals=list(goals);self.stage=0
    def surface(self,env):return ', then '.join('go to the '+c+' '+t for c,t in self.goals)
    def reset_verifier(self,env):super().reset_verifier(env);self.stage=0
    def update_objs_poss(self):pass
    def verify(self,action):
        if int(action) not in (0,1,2):return 'failure' # exploratory sequence restricted to GoTo skills
        if ground_front(self.env)==self.goals[self.stage]:self.stage+=1
        return 'success' if self.stage==len(self.goals) else 'continue'

def choose(z,history,key,intervention,rng):
    a=int(np.argmax(z));changed=False
    if intervention=='cycle' and history[-8:].count(key)>=3:
        ranked=np.argsort(-z[:3],kind='stable');a=next((int(x) for x in ranked if int(x)!=a),a);changed=True
    elif intervention.startswith('random:') and rng.random()<float(intervention.split(':')[1]):
        a=int(rng.choice([x for x in range(3) if x!=a]));changed=True
    return a,changed

def rollout(env,model,vocab,seed,device,goal=None,seq=None,intervention='none',horizon=None,pair_goals=None,head_goal=None):
    obs=reset(env,seed);u=env.unwrapped;stages=[];stage=0;history=[];actions=[];interventions=0;first_candidate=None;first_other=None;order_early=False;ret=0.;term=trunc=False;rng=np.random.default_rng(seed+9901)
    if seq:
        verifier=OrderedGoTo(seq);u.instrs=verifier;u.surface=verifier.surface(u);u.mission=u.surface;verifier.reset_verifier(u);obs=u.gen_obs();clauses=obs['mission'].split(', then ');assert [pair(m) for m in clauses]==list(seq);u.max_steps=len(seq)*u.room_size**2
    else:
        if goal is not None:obs=set_goal(u,goal)
        clauses=[obs['mission']];seq=None
    if horizon is not None:u.max_steps=horizon
    mission=obs['mission'];q=pair(clauses[0]);initial_visible=visible(obs,q);ever=initial_visible;initial_geometry=key_layout(u)
    while len(actions)<u.max_steps and not(term or trunc):
        clause=clauses[stage] if seq else clauses[0];key=obskey(obs,clause);z=policy(model,vocab,obs,clause,device,('go to the '+' '.join(head_goal)) if head_goal else None);a,changed=choose(z,history,key,intervention,rng);history.append(key);interventions+=changed;actions.append(a)
        obs,r,term,trunc,_=env.step(a);ret+=float(r);front=ground_front(u);local=local_front(obs)
        if first_other is None and front is not None:first_other=list(front)
        if pair_goals and first_candidate is None and front in pair_goals:first_candidate=list(front)
        ever=ever or visible(obs,q)
        if seq:
            if a in (0,1,2):
                assert local==front,'front cell observable mismatch'
                if stage<len(seq) and front in seq[stage+1:]:order_early=True
                if local==seq[stage]:stages.append(len(actions));stage+=1;history=[]
            assert stage==verifier.stage,'controller/independent verifier disagreement'
        if head_goal and first_candidate is not None:break # conflict diagnostic, not SR
    return {'seed':seed,'mission':mission,'geometry':initial_geometry,'success':bool(term and ret>0) if not head_goal else None,'return':ret if not head_goal else None,'steps':len(actions),'timed_out':bool(trunc or (not term and len(actions)>=u.max_steps)),'initial_visible':initial_visible,'ever_visible':ever,'actions':actions,'first_object':first_other,'first_candidate':first_candidate,'target':list(q),'subgoals_done':stage if seq else None,'stage_steps':stages,'early_future_goal_facing':order_early if seq else None,'interventions':int(interventions),'last8_alternating':len(actions)>=8 and all(actions[-8+i]==actions[-8+(i%2)] for i in range(8)) and set(actions[-8:])=={0,1}}

def evaluate(args):
    torch.set_num_threads(args.threads);torch.manual_seed(0);run=Path(args.run);out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    p,t,s=read();spec=json.loads(Path(args.split).read_text()) if args.split else s
    if args.mode in ('ood','seen','sequence','pair','branches') and args.split is None:raise ValueError('Provide frozen geometry protocol --split')
    # Gate enhanced model claims: require completed simulator replay for exact data split.
    if args.replay_audit:
        audit=json.loads(Path(args.replay_audit).read_text());assert audit['status']=='PASS' and audit['complete'] and audit['source_hash']==sha(DATA/'demos_s6n3_pool4700.npz')
    elif not args.allow_unvalidated:raise ValueError('Provide --replay-audit or explicitly --allow-unvalidated (exploratory only)')
    env=new_env(args.env);records=sorted((run/'records').glob('*.json'));assert records
    if args.fractions:records=[p for p in records if json.loads(p.read_text())['fraction'] in args.fractions]
    if args.mode=='standard':
        seeds=list(range(args.seed_start,args.seed_start+args.n));cases=[(s0,None,None,None,None,'standard') for s0 in seeds]
    elif args.mode in ('ood','seen'):
        cases=[(x['seed'],tuple(x['target' if args.mode=='ood' else 'seen_target']),None,None,None,args.mode) for x in spec['ood_scenes'][:args.n]]
    else:
        cases=[]
        for x in spec['sequence_scenes'][:args.n]:
            a,b,c=map(tuple,x['targets']);targets={'A':a,'B':b,'C':c}
            if args.mode=='sequence':
                for order in args.orders:cases.append((x['seed'],None,[targets[q] for q in order],None,None,order))
            elif args.mode=='pair':
                for q in (a,b):cases.append((x['seed'],q,None,(a,b),None,'A' if q==a else 'B'))
            else:
                for va,h in ((a,a),(b,b),(a,b),(b,a)):cases.append((x['seed'],va,None,(a,b),h,('A' if va==a else 'B')+('A' if h==a else 'B')))
    manifest={'run':str(run),'mode':args.mode,'environment':args.env,'cases':cases,'n_cases':len(cases),'horizon':args.horizon,'intervention':args.intervention,'data_split_sha256':sha(args.split or DATA/'splits.json'),'replay_validated':bool(args.replay_audit),'new_expert_calls':0,'checkpoint_records':[p.name for p in records]};dump(out/'manifest.json',manifest)
    summary=[]
    for rp in records:
        rec=json.loads(rp.read_text());train_split=rec.get('split_sha256',sha(DATA/'splits.json'))
        if args.replay_audit:assert audit['split_sha256']==train_split,'Replay audit must match checkpoint training split'
        if args.mode in ('ood','seen'):assert rec['protocol'] in ('strict','preserve') and args.split and train_split==sha(args.split),'Strict OOD claim requires checkpoint trained under the same geometry protocol'
        assert not {int(c[0]) for c in cases}&(set(rec['train_seeds'])|set(rec['val_seeds'])),'Evaluation seed leakage'
        cp=run/rec['checkpoint'];assert sha(cp)==rec['checkpoint_sha256'];ck=torch.load(cp,map_location=args.device,weights_only=True);model=Model(**ck['model_config']).to(args.device);model.load_state_dict(ck['state_dict']);model.eval();vocab=ck['vocab']
        if args.mode=='branches' and model.variant!='film':continue
        results=[]
        for seed,goal,seq,pair_goals,head_goal,label in cases:
            rr=rollout(env,model,vocab,seed,args.device,goal,seq,args.intervention,args.horizon,pair_goals,head_goal if args.mode=='branches' else None);rr['case']=label;rr['tag']=rec['tag'];results.append(rr)
        with (out/(rec['tag']+'.jsonl')).open('w') as f:
            for row in results:f.write(json.dumps(row)+'\n')
        for label in sorted({r['case'] for r in results}):
            rows=[r for r in results if r['case']==label];succ=[r for r in rows if r['success']];sr=None if args.mode=='branches' else len(succ)/len(rows)
            summary.append({'tag':rec['tag'],'case':label,'n':len(rows),'success':sr,'mean_return':None if args.mode=='branches' else statistics.mean(r['return'] for r in rows),'median_success_steps':statistics.median(r['steps'] for r in succ) if succ else None,'mean_steps':statistics.mean(r['steps'] for r in rows),'mean_subgoals':statistics.mean(r['subgoals_done'] for r in rows) if args.mode=='sequence' else None,'initial_visible_success':None if args.mode=='branches' or not any(r['initial_visible'] for r in rows) else statistics.mean(r['success'] for r in rows if r['initial_visible']),'last8_alt_failure':sum(r['success'] is False and r['last8_alternating'] for r in rows),'first_candidate_correct':statistics.mean(r['first_candidate']==r['target'] for r in rows) if args.mode=='pair' else None,'first_candidate_distribution':dict(Counter(str(r['first_candidate']) for r in rows)) if args.mode in ('pair','branches') else None})
        if args.mode=='sequence':
            for row in [r for r in summary if r['tag']==rec['tag']]:
                rr=[x for x in results if x['case']==row['case']];k=len(row['case']);row['stage_completion_counts']=[sum(x['subgoals_done']>=j for x in rr) for j in range(1,k+1)];prev=[len(rr)]+row['stage_completion_counts'][:-1];row['conditional_stage_success']=[n/d if d else None for n,d in zip(row['stage_completion_counts'],prev)];row['early_future_goal_facing_rate']=statistics.mean(x['early_future_goal_facing'] for x in rr)
        if args.mode=='pair':
            by=defaultdict(list)
            for rr in results:by[rr['seed']].append(rr)
            assert all(len(rs)==2 for rs in by.values());summary.append({'tag':rec['tag'],'case':'paired-both','n':len(by),'both_success':statistics.mean(all(x['success'] for x in rs) for rs in by.values()),'both_first_candidate_correct':statistics.mean(all(x['first_candidate']==x['target'] for x in rs) for rs in by.values()),'success':None})
        print(rec['tag'],[(r['case'],r['success']) for r in summary if r['tag']==rec['tag']],flush=True)
    env.close();dump(out/'summary.json',summary);dump(out/'complete.json',{'conditions':len(summary),'new_expert_calls':0})

def main():
    if os.getenv('BABYAI_DONE_ACTIONS'):raise SystemExit('Unset BABYAI_DONE_ACTIONS for the frozen task semantics')
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('prepare');a.add_argument('--out',required=True);a.add_argument('--max-candidates',type=int,default=100000)
    a=sub.add_parser('replay');a.add_argument('--out',required=True);a.add_argument('--split');a.add_argument('--n',type=int)
    a=sub.add_parser('eval');a.add_argument('--run',required=True);a.add_argument('--out',required=True);a.add_argument('--env',choices=ENV,default='s6n3');a.add_argument('--mode',choices=['standard','ood','seen','sequence','pair','branches'],default='standard');a.add_argument('--split');a.add_argument('--replay-audit');a.add_argument('--allow-unvalidated',action='store_true');a.add_argument('--fractions',nargs='+',type=int);a.add_argument('--n',type=int,default=300);a.add_argument('--seed-start',type=int,default=1000000);a.add_argument('--orders',nargs='+',choices=['AB','BA','ABC','ABA'],default=['AB','BA','ABC']);a.add_argument('--horizon',type=int);a.add_argument('--intervention',default='none');a.add_argument('--threads',type=int,default=1);a.add_argument('--device',default='cpu')
    args=p.parse_args()
    if args.cmd=='prepare':make_geometry_protocol(args.out,args.max_candidates)
    elif args.cmd=='replay':replay_audit(args.out,args.split,args.n)
    else:
        if args.mode!='standard' and args.env!='s6n3':raise ValueError('Frozen OOD and sequence manifests are S6N3-specific')
        evaluate(args)
if __name__=='__main__':main()
