"""Figures from released rows. Tested with NumPy 1.26.4 and Matplotlib 3.7.1."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
ink, blue, green, rust, pale = '#172e45','#3569a0','#007967','#ba4827','#e4eaf0'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
                     'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.spines.bottom':False,'axes.spines.left':False})


def save(fig, name):
    fig.savefig(here/(name+'.png'), dpi=220, bbox_inches='tight', pad_inches=.07)
    plt.close(fig)


def selection():
    data = json.loads((here.parent/'v6/study1/summary.json').read_text())
    fig, axes = plt.subplots(1,2,figsize=(10,2.55))
    for ax,key,label,scale in zip(axes,['drop_pct','turns'],['Drops (%)','Net turns per episode'],[100,1]):
        ax.set_title(label, loc='left',weight='bold',color=ink,pad=10)
        for i, b in enumerate(data['blocks'].values()):
            for arm,offset,color in [('numeric',.12,blue),('trace',-.12,rust)]:
                pair = [data['controllers'][b[r][arm]][key] for r in ['original','revised']]
                y = 3-i+offset
                ax.plot(pair,[y,y],lw=2.3,color=color)
                ax.scatter(pair,[y,y],s=51,edgecolor=color,linewidth=1.5,facecolor=['white',color],zorder=3)
        ax.set_yticks(range(4),['Block 4','Block 3','Block 2','Block 1'])
        ax.set_ylim(-.4,3.4)
        ax.set_xlim(*((-5,105) if scale==100 else (-.12,.68)))
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color=pale)
    fig.subplots_adjust(wspace=.32)
    fig.text(.125,-.055,'NUMERIC',color=blue,weight='bold')
    fig.text(.237,-.055,'TRACE',color=rust,weight='bold')
    fig.text(.345,-.055,'Open circles show original winners. Filled circles show revised winners.')
    save(fig,'selection')


def cycle():
    data = json.loads((here/'unitree/cycle.json').read_text())
    frames = data['frames']
    assert [r['step'] for r in frames]==list(range(11712,11904))
    fig, ax = plt.subplots(figsize=(10,3.22))
    ax.set_xlim(-2.22,8.01)
    ax.set_ylim(-.45,5.42)
    ax.axis('off')
    for x in range(9):
        ax.plot([x,x],[-.24,5.02], color=pale, lw=1,zorder=0)
    labels = ['Index','Middle','Ring','Little','Thumb','Palm']
    for i,name in enumerate(labels):
        y = 2.16-i*.42
        ax.text(-.13,y,name,ha='right',va='center')
        ax.plot([0,8],[y,y],color=pale,zorder=0)
        for t,row in enumerate(frames):
            if any(k.startswith(name.lower()) for k in row['links']):
                ax.add_patch(plt.Rectangle((t/24,y-.135),1/24+.003,.27,color=green,lw=0))
    for i in range(8):
        row = frames[i*24]
        x = i+.5
        ax.text(x,5.1,f'{i*120} ms',ha='center',weight='bold')
        u,v,_ = row['axis']
        ax.plot([x-.29*u,x+.29*u],[4.28-.5*v,4.28+.5*v],color=ink,lw=4,solid_capstyle='round')
        ax.scatter([x+.29*u],[4.28+.5*v],color=rust,s=29,zorder=4)
        for j,idx in enumerate((0,21)):
            ax.text(x,3.45-j*.41,f"{row['targets'][idx]:+.2f}",ha='center',color=blue)
    for label,y in [('Planar pen axis',4.28),('Index roll 1 (rad)',3.45),('Thumb yaw 3 (rad)',3.04)]:
        ax.text(-.13,y,label,ha='right',va='center',weight='bold')
    ax.text(-.13,2.55,'Pen contact',ha='right',va='center',weight='bold',color=green)
    ax.text(0,-.43,'One 960 ms command cycle   •   Each column spans 6 control ticks and 24 physics steps.',fontsize=9)
    save(fig,'cycle')


def screens():
    record = json.loads((here.parent/'v5_presentation/data/r154_repair.json').read_text())
    ranks = json.loads((here.parent/'v6/study1/protocol.json').read_text())['rankings']
    fig, axes = plt.subplots(1,4,figsize=(10,2.6),sharey=True)
    for i, ax in enumerate(axes):
        for arm, color in [('numeric', blue), ('trace', rust)]:
            key = f'b{i}_{arm}'
            for a in record['arms'][key]['attempts']:
                if not a['valid']:
                    continue
                d = a['screen']
                x, y = d['net_rotation_rad_mean'], d['drops']
                ax.scatter(x,y,color=color,s=26,zorder=3,alpha=.9)
                if a['attempt_id']==ranks[key]['original']:
                    ax.scatter(x,y,facecolor='none',edgecolor=color,s=118,zorder=4,linewidth=1.3)
        ax.set_title('Block '+str(i+1), weight='bold', loc='left',color=ink)
        ax.grid(color=pale)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_ylim(-1,34)
        ax.set_yticks([0,8,16,24,32])
    all_x = [a['screen']['net_rotation_rad_mean'] for g in record['arms'].values() for a in g['attempts'] if a['valid']]
    for ax in axes:
        ax.set_xlim(min(all_x)-.45,max(all_x)+.45)
    axes[0].set_ylabel('Drops per 32 cases')
    fig.text(.125,-.055,'NUMERIC',color=blue,weight='bold')
    fig.text(.237,-.055,'TRACE',color=rust,weight='bold')
    fig.text(.345,-.055,'Horizontal axis shows mean signed radians. Rings mark original winners.')
    save(fig,'screens')


if __name__=='__main__':
    selection()
    cycle()
    screens()
