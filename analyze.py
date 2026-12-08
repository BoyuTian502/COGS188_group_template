"""Generate report figures and summary tables from actual saved experiment logs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
P=Path(__file__).resolve().parent;R=P/'results';F=P/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'savefig.bbox':'tight','axes.titleweight':'bold'})
ALG=['A*','MC','Q-Learning']; COLORS={'A*':'#355e91','MC':'#b67527','Q-Learning':'#198579'}
meta=json.loads((R/'config.json').read_text());d=pd.read_csv(R/'evaluation_episodes.csv');t=pd.read_csv(R/'training_episodes.csv');c=pd.read_csv(R/'training_cost.csv');tune=pd.read_csv(R/'tuning.csv')
d['success']=d.event.eq(1);d['collision']=d.event.eq(2);d['timeout']=d.event.eq(0);d['successful_steps']=d.steps.where(d.success);d['successful_distance']=d.distance.where(d.success)
g=d.groupby(['density','noise','algorithm','seed']).agg(success=('success','mean'),collision=('collision','mean'),timeout=('timeout','mean'),ret=('return','mean'),decision=('decision_ms_total','sum'),total_steps=('steps','sum'),expansions=('expansions','sum')).reset_index();g['latency_ms']=g.decision/g.total_steps;g['expansions_per_action']=g.expansions/g.total_steps
s=g.groupby(['density','noise','algorithm']).agg(success=('success','mean'),success_sd=('success','std'),collision=('collision','mean'),collision_sd=('collision','std'),timeout=('timeout','mean'),ret=('ret','mean'),latency_ms=('latency_ms','mean'),expansions_per_action=('expansions_per_action','mean')).reset_index();path=d.groupby(['density','noise','algorithm']).agg(successful_steps=('successful_steps','mean'),successful_distance=('successful_distance','mean')).reset_index();s=s.merge(path,on=['density','noise','algorithm']);s=s.merge(c.groupby(['density','noise','algorithm']).seconds.mean().rename('training_seconds').reset_index(),how='left');s.to_csv(R/'summary.csv',index=False)
# Map and actual deterministic A* trajectory.
tr=pd.read_csv(R/'evaluation_transitions.csv');path0=tr.query("density=='medium' and noise==0 and algorithm=='A*' and seed==11 and episode==0");st=np.r_[path0.state.iloc[0],path0.next_state.to_numpy()];xy=np.column_stack((st%24,(st//24)%24));maps=meta['maps']['medium'];fig,ax=plt.subplots(figsize=(6.5,4.6));grid=np.zeros((24,24),int)
for x,y in maps['walls']:grid[y,x]=1
for x,y in maps['hazards_by_phase'][0]:grid[y,x]=2
ax.imshow(grid,origin='lower',cmap=ListedColormap(['#f2f5f7','#46566a','#dc8b65']),vmin=0,vmax=2,extent=(-.5,23.5,-.5,23.5));ax.set_xticks(np.arange(-.5,24,1),minor=True);ax.set_yticks(np.arange(-.5,24,1),minor=True);ax.grid(which='minor',color='#bfc9d1',linewidth=.3);ax.tick_params(which='minor',bottom=False,left=False);ax.plot(*xy.T,'o-',markersize=3,color='#1a8579',linewidth=1.5,label='Observed A* path');ax.scatter([1,22],[1,22],s=65,c=['#1c5486','#54a05c'],zorder=5);ax.text(1,1.7,'Start',ha='center',fontsize=8);ax.text(22,21,'Goal',ha='right',fontsize=8);ax.set(xlabel='x (cell)',ylabel='y (cell)',title='24 × 24 map and deterministic A* trajectory');ax.legend(handles=[Patch(color='#46566a',label='Wall'),Patch(color='#dc8b65',label='Hazard, phase 0'),plt.Line2D([],[],color='#1a8579',label='Observed path')],loc='upper left',bbox_to_anchor=(1.02,1),frameon=False);fig.savefig(F/'map.png');plt.close(fig)
# Learning curves: means of within-seed per-bin behavior-policy episode returns and success.
x=t.query("density=='medium' and noise==0.1").copy();x['bin']=np.minimum(np.ceil(x.cumulative_steps/25000).astype(int),10);x['success']=x.event.eq(1);curve=x.groupby(['algorithm','seed','bin']).agg(ret=('return','mean'),success=('success','mean')).reset_index();fig,axs=plt.subplots(1,2,figsize=(8,3.3),sharex=True)
for alg in ALG[1:]:
 v=curve[curve.algorithm.eq(alg)].groupby('bin')
 for ax,col,label in zip(axs,['ret','success'],['Discounted base return','Behavior success (%)']):
  z=v[col].agg(['mean','std']);scale=100 if col=='success' else 1;xx=z.index.to_numpy()*25;yy=z['mean'].to_numpy()*scale;sd=z['std'].fillna(0).to_numpy()*scale;ax.plot(xx,yy,marker='o',ms=3,label=alg,color=COLORS[alg]);ax.fill_between(xx,yy-sd,yy+sd,color=COLORS[alg],alpha=.13);ax.set(xlabel='Training steps (thousands)',ylabel=label);ax.grid(alpha=.2)
axs[1].set_ylim(bottom=0);axs[0].legend(frameon=False);fig.suptitle('Training behavior: medium hazards, 10% noise');fig.tight_layout();fig.savefig(F/'learning.png');plt.close(fig)
# Outcome rates; sample variability for success and collision shown separately in report table.
fig,axs=plt.subplots(1,2,figsize=(8,3.25),sharey=True)
for ax,metric,title in zip(axs,['success','collision'],['Goal success rate','Collision rate']):
 for alg in ALG:
  q=s.query("density=='medium' and algorithm==@alg").sort_values('noise');ax.errorbar(q.noise*100,q[metric]*100,yerr=q[metric+'_sd']*100,color=COLORS[alg],marker='o',capsize=3,label=alg)
 ax.set(title=title,xlabel='Movement error probability (%)',xticks=[0,10,20],ylim=(-5,110),ylabel='Episodes (%)');ax.grid(alpha=.2)
axs[1].legend(frameon=False,loc='upper right',fontsize=8);fig.tight_layout();fig.savefig(F/'noise.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(7.5,3.5));positions=np.arange(3);width=.24
for i,alg in enumerate(ALG):
 q=s[(s.noise==.1)&(s.algorithm==alg)].set_index('density').loc[['low','medium','high']];bottom=np.zeros(3)
 for metric,color in [('success','#268575'),('collision','#ca6e55'),('timeout','#a9b3c0')]:
  vals=q[metric].to_numpy()*100;ax.bar(positions+(i-1)*width,vals,width,bottom=bottom,color=color,label=metric.title() if i==0 else None);bottom+=vals
 for x0 in positions+(i-1)*width:ax.text(x0,-4,alg.replace('Q-Learning','QL'),ha='center',va='top',fontsize=8)
ax.set(xticks=positions,xticklabels=['Low (3)','Medium (6)','High (9)'],ylabel='Episodes (%)',ylim=(0,105),title='Hazard-density comparison at 10% movement noise');ax.tick_params(axis='x',pad=16);ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.22));fig.tight_layout();fig.savefig(F/'density.png');plt.close(fig)
# Validate complete records; no missing/duplicated episode keys and transitions correspond to reported step counts.
assert len(d)==7500 and not d.duplicated(['density','noise','algorithm','seed','episode']).any()
assert len(tr)==d.steps.sum() and t.steps.sum()==12500000
assert ((d.success.astype(int)+d.collision.astype(int)+d.timeout.astype(int))==1).all()
print('Validated',len(d),'evaluation episodes;',len(tr),'evaluation transitions;',len(t),'training episodes.')
