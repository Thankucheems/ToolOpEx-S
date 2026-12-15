"""Standalone scientific figures: all seeds, fixed-LR and CALIB-selected shown separately."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];out=ROOT/'output/R21_INTERFACE_LR_20261208'
paths={'original':ROOT/'output/R17_REPLICATION_READOUT_20261208/ANALYSIS.json',
       'fixed':ROOT/'output/R20_INTERFACE_READOUT_20261208/ANALYSIS.json',
       'selected':out/'SELECTED_ANALYSIS.json'}
data={k:json.loads(p.read_text(encoding='utf-8'))['models'] for k,p in paths.items()}
seeds=(20261208,20261209,20261210);groups=('semantic','shared','type');panels=('single','composition','binding')
colors=('#2463A6','#D97724','#29916F');records=[]
for policy,key in [('fixed_high','fixed'),('calib_selected','selected')]:
    fig,axes=plt.subplots(3,3,figsize=(11.4,8.8),sharex=True,sharey=True)
    for i,group in enumerate(groups):
        for j,panel in enumerate(panels):
            ax=axes[i,j]
            for seed,color in zip(seeds,colors):
                values=[data['original'][group+'_'+str(seed)][panel]['correct']]
                for interface in ('target_single','target_pair'):
                    values.append(data[key][interface+'_'+group+'_'+str(seed)]['counts'][panel]['correct'])
                ax.plot(range(3),values,'o-',color=color,linewidth=1.2,markersize=4.5,alpha=.9,label=str(seed))
                records.append(dict(policy=policy,group=group,panel=panel,seed=seed,counts=values))
            ax.set_ylim(0,148);ax.set_yticks([0,36,72,108,144]);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
            ax.set_xticks(range(3),['Original','A: target\n(single)','B: target\n(paired)'])
            if i==0:ax.set_title({'single':'Single: ordinary prompt','composition':'Local composition','binding':'Local role binding'}[panel],fontsize=11,pad=10)
            if j==0:ax.set_ylabel({'semantic':'Semantic (3 banks)','shared':'Shared (1 bank)','type':'Type (2 banks)'}[group]+'\nCorrect / 144',fontsize=10)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.955),frameon=False,title='Training-order seed')
    title='Fixed learning rate: 3e-5 in every condition' if policy=='fixed_high' else 'A/B learning rates selected by three-seed CALIB sum'
    fig.suptitle(title,fontsize=14,y=.995)
    foot='Same DEV panels and repeated components; seeds are not independent data. B includes paired-context training.'
    if policy=='calib_selected':foot+='\nOriginal remains fixed at 3e-5; this panel includes extra A/B hyperparameter selection.'
    fig.text(.5,.018,foot,ha='center',va='bottom',fontsize=9)
    fig.tight_layout(rect=[0,.065,1,.91]);fig.savefig(out/(policy+'_interface_seeds.png'),dpi=180);fig.savefig(out/(policy+'_interface_seeds.pdf'));plt.close(fig)
(out/'FIGURE_DATA.json').write_text(json.dumps(dict(source_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},records=records),indent=2),encoding='utf-8')
print('Saved two PNG/PDF figures and FIGURE_DATA.json')
