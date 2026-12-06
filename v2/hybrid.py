"""Exploratory manipulation hybrids on real MiniGrid. No new expert labels.
All action choices use observations and mission text only; env internals are
used to set the custom tasks and to attach MiniGrid's independent verifier.
"""
from __future__ import annotations
from collections import deque
import re
import numpy as np
from .sim import reset, policy, local_front, set_goal, goal_pairs
from .data import COLORS,TYPES,pair
from minigrid.envs.babyai.core.verifier import PickupInstr, GoToInstr, BeforeInstr, ObjDesc

D=((0,-1),(1,0),(0,1),(-1,0))  # local x-first view, agent faces up

def cell_pair(cell):
    t,c,_=map(int,cell)
    return (COLORS[c],TYPES[t-5]) if t in (5,6,7) and 0<=c<6 else None

def carrying(obs):
    a=obs['image'];return cell_pair(a[a.shape[0]//2,a.shape[1]-1])

def descriptor(q):return ObjDesc(q[1],q[0])

def front_cell(obs):
    a=obs['image'];return tuple(map(int,a[a.shape[0]//2,a.shape[1]-2]))

def mask_carry(obs):
    """Explicit hybrid input adapter: do not present carried item as a target."""
    a=obs['image'].copy();a[a.shape[0]//2,a.shape[1]-1]=[1,0,0]
    return {**obs,'image':a}

def local_plan(obs,target_cells,drop=False):
    """BFS over OBSERVED free cells only, including turns. None means unknown path.
    Return first action or drop/toggle when already in a legal execution pose.
    target_cells contains coordinates derived solely from the 7x7 observation.
    """
    a=obs['image'];w,h=a.shape[:2];start=(w//2,h-1,0);targets=set(target_cells)
    if not targets:return None
    def inside(p):return 0<=p[0]<w and 0<=p[1]<h
    def free(p):
        if not inside(p):return False
        t,_,s=map(int,a[p]);return p==start[:2] or t in (1,3) or (t==4 and s==0)
    def valid_drop(p):return inside(p) and int(a[p][0])==1 and any(abs(p[0]-x)+abs(p[1]-y)==1 for x,y in targets)
    def front(s):x,y,d=s;dx,dy=D[d];return x+dx,y+dy
    q=deque([(start,[])]) ; seen={start}
    while q:
        st,actions=q.popleft();p=front(st)
        if (valid_drop(p) if drop else p in targets):return actions[0] if actions else (4 if drop else 5)
        x,y,d=st
        for act,new in ((0,(x,y,(d-1)%4)),(1,(x,y,(d+1)%4)),(2,(*p,d))):
            if act==2 and not free(p):continue
            if new not in seen:seen.add(new);q.append((new,actions+[act]))
    return None

def cells_for(obs,q):
    a=obs['image'];return [tuple(map(int,x)) for x in np.argwhere((a[...,0]==5+TYPES.index(q[1]))&(a[...,1]==COLORS.index(q[0])))]

def mission_pairs(m):
    return [(c,t) for c,t in re.findall(r'\b(red|green|blue|purple|yellow|grey) (key|ball|box)\b',m)]

def nav(model,vocab,obs,q,device,rng,history):
    mission='go to the '+' '.join(q);z=policy(model,vocab,mask_carry(obs) if carrying(obs) else obs,mission,device)
    # Only navigation actions permitted in the learned skill. Explicit hybrid mask.
    a=int(np.argmax(z[:3]));key=(obs['image'].tobytes(),int(obs['direction']),q)
    if history[-8:].count(key)>=3:
        a=int(np.argsort(-z[:3],kind='stable')[1])
    history.append(key);return a

def explore(obs,rng):
    # Fixed observation-only exploration policy, shared across all hybrids.
    t,_,s=front_cell(obs);free=t in (1,3) or (t==4 and s==0)
    return int(rng.choice([0,1,2],p=[.2,.2,.6])) if free else int(rng.integers(0,2))

def rollout_hybrid(env,model,vocab,seed,device,task,goals=None):
    obs=reset(env,seed);u=env.unwrapped
    if task in ('pickup','pickup_then_goto'):
        assert goals and len(goals)==(1 if task=='pickup' else 2)
        a=tuple(goals[0]);b=tuple(goals[1]) if len(goals)>1 else None
        ins=PickupInstr(descriptor(a),strict=True)
        if b:ins=BeforeInstr(ins,GoToInstr(descriptor(b)))
        u.instrs=ins;u.surface=ins.surface(u);u.mission=u.surface;ins.reset_verifier(u)
        u.max_steps=u.room_size**2*(2 if b else 1)+4
        obs=u.gen_obs();parsed=mission_pairs(obs['mission']);assert parsed==[tuple(x) for x in goals]
    elif task=='putnext':
        parsed=mission_pairs(obs['mission']);assert len(parsed)==2,obs['mission'];a,b=parsed
    elif task=='unlock':
        a=b=None
    else:raise ValueError(task)
    mission=obs['mission'];history=[];actions=[];door_color=None;picked=False;term=trunc=False;ret=0.;rng=np.random.default_rng(seed+5571)
    while len(actions)<u.max_steps and not(term or trunc):
        hand=carrying(obs);front=local_front(obs)
        if task=='unlock':
            im=obs['image'];doors=np.argwhere((im[...,0]==4)&(im[...,2]==2))
            if door_color is None and len(doors):
                colors=sorted({int(im[x,y,1]) for x,y in doors});door_color=COLORS[colors[0]] if len(colors)==1 else None
            if door_color is None:act=explore(obs,rng)
            elif hand!=(door_color,'key'):
                target=(door_color,'key');act=3 if front==target else nav(model,vocab,obs,target,device,rng,history)
            else:
                positions=[tuple(map(int,x)) for x in np.argwhere((im[...,0]==4)&(im[...,1]==COLORS.index(door_color))&(im[...,2]==2))]
                act=local_plan(obs,positions)
                if act is None:act=explore(obs,rng)
        elif hand!=a:
            act=3 if front==a and hand is None else nav(model,vocab,obs,a,device,rng,history)
        elif task=='pickup':
            # A successful pickup should have ended the real environment.
            raise RuntimeError('Pickup completed without official verifier termination')
        elif task=='pickup_then_goto':
            act=nav(model,vocab,obs,b,device,rng,history)
        else:
            act=local_plan(obs,cells_for(obs,b),drop=True)
            if act is None:
                act=explore(obs,rng) if front==b else nav(model,vocab,obs,b,device,rng,history)
        actions.append(int(act));obs,r,term,trunc,_=env.step(int(act));ret+=float(r);picked=picked or carrying(obs) is not None
    return {'seed':seed,'mission':mission,'success':bool(term and ret>0),'return':ret,'steps':len(actions),'actions':actions,'picked_up':picked,'timed_out':bool(trunc or (not term and len(actions)>=u.max_steps)),'controller':'learned navigation + observation-only rules/BFS; NOT end-to-end manipulation','door_color_observed':door_color}
