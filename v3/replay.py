"""Replay archived real failures with the official MiniGrid renderer.
Full frames are for analysis only, never fed to the policy.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from v2.data import ROOT,pair,sha
from v2.train import dump
from v3.evaluate import load,decision

def run(out,casefile):
    from v2.sim import new_env,reset,key_layout,visible,local_front
    import pygame
    torch.set_num_threads(1);pygame.font.init();font=pygame.font.Font(None,23);small=pygame.font.Font(None,19)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);cases=json.loads(Path(casefile).read_text());results=[]
    for c in cases:
        r=c['episode'];tag=c['tag'];record=ROOT/c['record'];record_data=json.loads(record.read_text());cp=record.parent.parent/record_data['checkpoint'];assert sha(cp)==c['checkpoint_sha256'];m,v,rec=load(cp,record);e=new_env('s6n3');frames=[];traces=[];seen={};wrong=None;loop=None;ret=0.;term=trunc=False;match=0
        try:
            obs=reset(e,r['seed']);u=e.unwrapped;assert obs['mission']==r['mission'] and key_layout(u)==r['geometry'];q=pair(obs['mission']);hid=None
            def capture():
                pos=tuple(map(int,u.agent_pos));di=int(u.agent_dir);front=local_front(obs);arr=u.get_frame(highlight=True,tile_size=48);frames.append(arr.copy());return {'position':list(pos),'direction':di,'front':list(front) if front else None,'target_visible':visible(obs,q)}
            traces.append(capture())
            for i,a in enumerate(r['actions']):
                assert not(term or trunc);z,hid=decision(m,v,obs,r['mission'],hid);greedy=int(z.argmax());match+=int(a==greedy);traces[-1].update({'recorded_action':a,'greedy_action':greedy,'action_logits':z.tolist()});obs,reward,term,trunc,_=e.step(a);ret+=float(reward);traces.append(capture());st=traces[-1];key=(tuple(st['position']),st['direction'])
                if wrong is None and st['front'] and tuple(st['front'])!=q:wrong=i+1
                if loop is None and key in seen:loop=i+1
                seen[key]=i+1
            assert bool(term and ret>0)==r['success'] and abs(ret-r['return'])<1e-8 and len(traces)==len(r['actions'])+1
            # Choose actual frames from the verified replay, not illustrative maps.
            ids=list(dict.fromkeys([0,wrong if wrong is not None else min(2,len(frames)-1),loop if loop is not None else len(frames)//2,len(frames)-1]));w,h=frames[0].shape[1],frames[0].shape[0];pad=16;canvas=pygame.Surface((pad+(w+pad)*len(ids),h+120));canvas.fill((246,248,251))
            canvas.blit(font.render(f"Seed {r['seed']} | {r['mission']} | {'SUCCESS' if r['success'] else 'TIMEOUT/FAILURE'}",True,(30,42,63)),(pad,12));canvas.blit(small.render('Official MiniGrid replay; highlighted cells = agent view. Full map is analysis only.',True,(72,82,98)),(pad,39))
            for j,k in enumerate(ids):
                x=pad+j*(w+pad);img=pygame.surfarray.make_surface(np.transpose(frames[k],(1,0,2)));canvas.blit(img,(x,65));s=traces[k];front=' '.join(s['front']) if s['front'] else 'none';canvas.blit(small.render(f"Step {k} | target visible: {s['target_visible']}",True,(30,42,63)),(x,h+72));canvas.blit(small.render(f"Facing: {front}",True,(30,42,63)),(x,h+92))
            name=f"{r['seed']}-{c['kind']}";pygame.image.save(canvas,str(out/(name+'.png')));meta={'case':c,'trace':traces,'first_non_target_facing_step':wrong,'first_repeated_pose_step':loop,'recorded_policy_action_match':match,'action_count':len(r['actions']),'verified_return':ret,'verified_success':bool(term and ret>0),'new_expert_calls':0};dump(out/(name+'.json'),meta);results.append({'case':name,'frames':ids,'policy_action_match':match,'steps':len(r['actions']),'success':r['success']});print('REPLAY',name,match,'/',len(r['actions']),flush=True)
        finally:e.close()
    dump(out/'complete.json',{'cases':results,'new_expert_calls':0,'status':'COMPLETE'})

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--cases',required=True);x=a.parse_args();run(x.out,x.cases)
