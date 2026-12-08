"""Reproducible independent implementation of the navigation proposal."""
import csv,json,math,time,platform,heapq
from pathlib import Path
import numpy as np
from numba import njit
R=Path(__file__).resolve().parent/'results';R.mkdir(exist_ok=True)
L=24; N=L*L*4; A=17; H=250; GAMMA=.99; BUDGET=250000; SEEDS=[11,22,33,44,55]; EVAL=100
DIR=[(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1)]
CONDS=[('medium',0.),('medium',.1),('medium',.2),('low',.1),('high',.1)]
@njit
def sid(x,y,p):return (p*L+y)*L+x

def layout(d):
 w=set()
 for x,gaps in [(6,{3,4,11,12,19,20}),(12,{5,6,13,14,20,21}),(18,{2,3,10,11,17,18})]:w.update((x,y) for y in range(1,23) if y not in gaps)
 cycles=[[(5,3),(5,4),(7,4),(7,3)],[(11,13),(11,14),(13,14),(13,13)],[(17,17),(17,18),(19,18),(19,17)],[(5,11),(5,12),(7,12),(7,11)],[(11,5),(11,6),(13,6),(13,5)],[(17,10),(17,11),(19,11),(19,10)],[(10,19),(10,20),(11,20),(11,19)],[(20,20),(20,21),(21,21),(21,20)],[(4,5),(4,6),(5,6),(5,5)]]
 return w,[{c[t] for c in cycles[:{'low':3,'medium':6,'high':9}[d]]} for t in range(4)]
def build(d):
 w,haz=layout(d); nxt=np.empty((N,A,4),np.int32); r=np.empty((N,A,4)); e=np.zeros((N,A,4),np.int8); dist=np.zeros((N,A,4)); costs=np.array([.5 if a==16 else (1+a//8)*math.hypot(*DIR[a%8]) for a in range(A)]); h=np.empty(N)
 for s in range(N):
  x,y,p=s%L,(s//L)%L,s//(L*L); p2=(p+1)%4;h[s]=math.hypot(x-22,y-22)
  for a in range(A):
   for o in range(4):
    dx,dy=(0,0) if a==16 or o==1 else DIR[(a%8+(1 if o==2 else -1 if o==3 else 0))%8]; length=0 if (dx,dy)==(0,0) else 1+a//8; xx,yy=x,y; event=0;travel=0.
    for _ in range(length):
     tx,ty=xx+dx,yy+dy
     if not(0<=tx<L and 0<=ty<L) or (tx,ty) in w or (tx,ty) in haz[p] or (dx and dy and ((xx+dx,yy) in w or (xx,yy+dy) in w)):
      event=2;break
     xx,yy=tx,ty;travel+=math.hypot(dx,dy)
    if not event and ((xx,yy) in haz[p] or (xx,yy) in haz[p2]):event=2
    if not event and (xx,yy)==(22,22):event=1
    nxt[s,a,o]=(p2*L+yy)*L+xx;e[s,a,o]=event;dist[s,a,o]=travel;r[s,a,o]=-costs[a]+(100 if event==1 else -100 if event==2 else 0)
 return nxt,r,e,dist,costs,-2*h,h
@njit
def greedy(q,s):
 best=-1e300;chosen=0;ties=0
 for a in range(A):
  v=q[s,a]
  if v>best:best=v;chosen=a;ties=1
  elif v==best:
   ties+=1
   if np.random.randint(ties)==0:chosen=a
 return chosen
@njit
def train(nxt,r,e,pot,p,method,alpha,eps,budget,seed):
 np.random.seed(seed);q=np.zeros((N,A));visits=np.zeros((N,A),np.int64);stamp=np.zeros((N,A),np.int64);ss=np.empty(H,np.int32);aa=np.empty(H,np.int32);rr=np.empty(H);ret=np.empty(H);logs=np.empty((budget,5));steps=0;ep=0
 while steps<budget:
  ep+=1;s=sid(1,1,0);base=0.;disc=1.;event=0;t=0
  while t<H and steps<budget:
   a=np.random.randint(A) if np.random.random()<eps else greedy(q,s);o=np.random.randint(1,4) if a!=16 and np.random.random()<p else 0;sp=nxt[s,a,o];reward=r[s,a,o];event=e[s,a,o];shaped=reward+GAMMA*(0. if event else pot[sp])-pot[s]
   if method==1:q[s,a]+=alpha*(shaped+(0. if event else GAMMA*np.max(q[sp]))-q[s,a])
   else:ss[t]=s;aa[t]=a;rr[t]=shaped
   base+=disc*reward;disc*=GAMMA;t+=1;steps+=1;s=sp
   if event:break
  if method==0:
   g=0.
   for i in range(t-1,-1,-1):g=rr[i]+GAMMA*g;ret[i]=g
   for i in range(t):
    st=ss[i];a=aa[i]
    if stamp[st,a]!=ep:stamp[st,a]=ep;visits[st,a]+=1;q[st,a]+=(ret[i]-q[st,a])/visits[st,a]
  logs[ep-1]=np.array([steps,t,base,event,ep],dtype=np.float64)
 return q,logs[:ep].copy()
@njit
def astar(s,nxt,e,c,h):
 g=np.full(N,np.inf);g[s]=0.;first=np.full(N,-1,np.int32);heap=[(h[s],0.,s)];ex=0
 while heap:
  f,gv,u=heapq.heappop(heap)
  if gv>g[u]+1e-10:continue
  ex+=1
  if h[u]==0.:return first[u] if first[u]>=0 else 16,ex
  for a in range(A):
   if e[u,a,0]==2:continue
   v=np.int64(nxt[u,a,0]);ng=gv+c[a]
   if ng<g[v]-1e-10:g[v]=ng;first[v]=a if u==s else first[u];heapq.heappush(heap,(ng+h[v],ng,v))
 return 16,ex

def evaluate(arr,p,alg,q,seed,n=EVAL,collect=False):
 nxt,r,e,dist,c,pot,h=arr;rng=np.random.default_rng(seed);rows=[];tr=[]
 for ep in range(n):
  s=sid(1,1,0);total=travel=0.;ns=ex=0;event=0;draw=rng.random(H);modes=rng.integers(1,4,H)
  for t in range(H):
   start=time.perf_counter_ns()
   if alg=='A*':a,k=astar(s,nxt,e,c,h);ex+=k
   else:a=int(np.argmax(q[s]))
   ns+=time.perf_counter_ns()-start;o=int(modes[t]) if a!=16 and draw[t]<p else 0;sp=int(nxt[s,a,o]);event=int(e[s,a,o]);reward=float(r[s,a,o]);total+=GAMMA**t*reward;travel+=float(dist[s,a,o])
   if collect:tr.append((ep,t,s,a,o,sp,reward,event))
   s=sp
   if event:break
  rows.append((ep,t+1,total,travel,event,ns/1e6,ex))
 return rows,tr

def save(name,header,rows):
 with (R/name).open('w',newline='') as f:w=csv.writer(f);w.writerow(header.split(','));w.writerows(rows)
def main():
 start=time.perf_counter();arr=build('medium');nxt,r,e,d,c,pot,h=arr;s=sid(1,1,0)
 assert nxt.shape==(2304,17,4) and nxt[s,16,0]==sid(1,1,1) and nxt[s,8,0]==sid(1,3,1)
 assert e[sid(5,1,0),2,0]==2 and e[sid(5,2,0),8,0]==2 and nxt[s,2,1]==sid(1,1,1) and e[sid(21,22,0),2,0]==1
 assert np.all(h[:,None]<=c[None,:]+h[nxt[:,:,0]]+1e-9)
 assert evaluate(arr,0.,'A*',None,123,1)[0][0][4]==1
 for m in [0,1]:
  q,log=train(nxt,r,e,pot,.1,m,.1,.2,3000,42);assert log[-1,0]==3000 and np.isfinite(q).all() and np.any(q!=0)
 print('Smoke tests passed',flush=True);tuning=[];selected={}
 for alg,m in [('MC',0),('Q-Learning',1)]:
  candidates=[(.1,.1),(.1,.2),(.1,.3)] if m==0 else [(.05,.2),(.1,.2),(.1,.1),(.1,.3)]
  for alpha,eps in candidates:
   for seed in [101,102]:
    q,log=train(nxt,r,e,pot,.1,m,alpha,eps,BUDGET,seed);v=np.array(evaluate(arr,.1,alg,q,seed+10000,50)[0]);tuning.append([alg,alpha,eps,seed,np.mean(v[:,4]==1),np.mean(v[:,4]==2),np.mean(v[:,2])])
  opts=[]
  for alpha,eps in candidates:
   v=np.array([row[4:] for row in tuning if row[:3]==[alg,alpha,eps]]);opts.append((v[:,0].mean(),-v[:,1].mean(),v[:,2].mean(),alpha,eps))
  selected[alg]=list(max(opts)[-2:]);print('Selected',alg,selected[alg],flush=True)
 save('tuning.csv','algorithm,alpha,epsilon,seed,success,collision,return',tuning);trainrows=[];evalrows=[];trans=[];times=[];maps={}
 for density,p in CONDS:
  arr=build(density);w,hz=layout(density);maps[density]={'walls':sorted(w),'hazards_by_phase':[sorted(v) for v in hz]}
  for seed in SEEDS:
   for alg in ['A*','MC','Q-Learning']:
    q=None
    if alg!='A*':
     alpha,eps=selected[alg];t0=time.perf_counter();q,logs=train(arr[0],arr[1],arr[2],arr[5],p,0 if alg=='MC' else 1,alpha,eps,BUDGET,seed);seconds=time.perf_counter()-t0;trainrows.extend((density,p,alg,seed,*row) for row in logs);times.append([density,p,alg,seed,BUDGET,seconds])
    rows,tr=evaluate(arr,p,alg,q,seed+20000,EVAL,True);evalrows.extend((density,p,alg,seed,*row) for row in rows);trans.extend((density,p,alg,seed,*row) for row in tr)
   print('Completed',density,p,seed,flush=True)
 save('training_episodes.csv','density,noise,algorithm,seed,cumulative_steps,steps,return,event,episode',trainrows);save('evaluation_episodes.csv','density,noise,algorithm,seed,episode,steps,return,distance,event,decision_ms_total,expansions',evalrows);save('evaluation_transitions.csv','density,noise,algorithm,seed,episode,step,state,action,outcome,next_state,reward,event',trans);save('training_cost.csv','density,noise,algorithm,seed,steps,seconds',times)
 meta={'map_size':L,'actions':A,'max_steps':H,'gamma':GAMMA,'training_budget':BUDGET,'seeds':SEEDS,'evaluation_per_seed':EVAL,'development_seeds':[101,102],'selected':selected,'conditions':CONDS,'start':[1,1],'goal':[22,22],'maps':maps,'python':platform.python_version(),'platform':platform.platform(),'cpu':platform.processor(),'numpy':np.__version__,'elapsed_seconds':time.perf_counter()-start};(R/'config.json').write_text(json.dumps(meta,indent=2));print('Done',meta['elapsed_seconds'],flush=True)
if __name__=='__main__':main()
