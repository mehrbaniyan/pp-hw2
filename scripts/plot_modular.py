import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from benchmark_modular import BUILDS
from plot_memory import load, groups, stats, save_csv


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    args = p.parse_args()
    out = args.out
    grouped = groups(load(out/'timings.csv'),('workload','G','version','N_requested','tile','build'))
    cases = list(dict.fromkeys(key[:-1] for key in grouped))
    records = []
    for case in cases:
        workload,g,v,n,tile = case
        reps = {r['repeat'] for b in BUILDS for r in grouped[(*case,b)]}
        if len(reps) != 1:
            raise ValueError(f'Repeat counts differ: {case}')
        baseline = stats(grouped[(*case,'original')],'time_s')
        for b in BUILDS:
            t,lo,hi = stats(grouped[(*case,b)],'time_s')
            s,slo,shi = (1.,1.,1.) if b=='original' else (baseline[0]/t,baseline[1]/hi,baseline[2]/lo)
            records.append(dict(workload=workload,G=int(g),version=v,N=int(n),tile=tile,build=b,
                                repeat=int(next(iter(reps))),median_s=t,min_s=lo,max_s=hi,
                                speedup=s,speedup_min=slo,speedup_max=shi))
            print(f'{workload} G={g} {v} N={n} {b:8s}: {t:.9f}s S={s:.3f} ({slo:.3f}-{shi:.3f})')
    save_csv(out/'modular.csv',records)

    for workload in ('solver','diagnostic'):
        cases_w = [c for c in cases if c[0]==workload]
        labels = [f'{v}\nG={g}, N={n}' for _,g,v,n,_ in cases_w]
        fig,ax = plt.subplots(figsize=(max(7,1.35*len(cases_w)),4.3))
        for b,offset,color,label in [('modular',-.16,'#237F85','Modular'),('lto',.16,'#99394D','Modular LTO')]:
            rr = [r for r in records if r['workload']==workload and r['build']==b]
            y = [r['speedup'] for r in rr]
            ax.errorbar([i+offset for i in range(len(rr))],y,
                        yerr=[[v-r['speedup_min'] for v,r in zip(y,rr)],
                              [r['speedup_max']-v for v,r in zip(y,rr)]],
                        fmt='o',capsize=3,color=color,label=label)
        ax.axhline(1,color='gray',linestyle='--',linewidth=1,label='Original')
        ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel='Speedup over original',
               title=f'{workload.capitalize()} build comparison')
        ax.grid(axis='y',alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out/f'modular_{workload}.png',dpi=220)
        plt.close(fig)


if __name__ == '__main__':
    main()
