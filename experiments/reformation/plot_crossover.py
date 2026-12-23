"""Generate the Phase V square-interaction figure."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results'/'reformation'
def main():
    data=json.loads((OUT/'square_fragmentation.json').read_text())['rows']
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for q in sorted({r['q'] for r in data}):
        z=[r for r in data if r['q']==q]
        ax[0].plot([r['interaction_fraction'] for r in z],[r['relative_output_error'] for r in z],marker='o',label=f'q={q}')
    ax[0].set(xlabel='fraction of block interactions retained',ylabel='relative output error',yscale='log',title='Square block interaction ablation'); ax[0].legend()
    q=json.loads((OUT/'quadratic_recovery.json').read_text())['measured_speedup_fit']['cells']
    ax[1].plot([r[0] for r in q],[r[1] for r in q],marker='o'); ax[1].axhline(1,color='k',lw=.8); ax[1].set(xlabel='X',ylabel='measured CPU speedup',title='Row-fragment negative control')
    fig.tight_layout(); fig.savefig(OUT/'crossover.png',dpi=180); print(OUT/'crossover.png')
if __name__=='__main__': main()
