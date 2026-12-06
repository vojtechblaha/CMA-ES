#!/usr/bin/env python3
"""Publication-oriented analysis of CMA-ES ADA summary CSVs. Stdlib + pandas/numpy/matplotlib."""
from __future__ import annotations
import argparse
import html
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LOG = logging.getLogger('report')
FACTORS = ['approach', 'ppd', 'classification_head', 'regression_head', 'use_cmaes_values']
PREFERRED = ['ood_mean_cls_bal_acc','ood_mean_cls_acc','ood_mean_reg_nrmse',
             'id_mean_cls_bal_acc','id_mean_cls_acc','id_mean_reg_nrmse',
             'ood_group_bal_acc','ood_group_acc','id_group_bal_acc','id_group_acc',
             'ood_future_cls_acc','ood_future_reg_nrmse','id_future_cls_acc','id_future_reg_nrmse']
EXCLUDE_NUMERIC = {'dimension','ppd','seed','n_holdouts','embedding_dim','points_per_dim','n_classes','n_runs'}
HIGHER_PATTERNS = ('acc', 'f1', 'auc', 'r2', 'pearson', 'spearman', 'precision', 'recall')
LOWER_PATTERNS = ('nrmse', 'rmse', 'mae', 'loss', 'error', 'nll', 'brier', 'mse')


def slug(x):
    value = re.sub(r'[^a-zA-Z0-9_.-]+', '_', str(x)).strip('_.')
    return value[:85] or 'unknown'


def safe_csv(df, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path,index=False,encoding='utf-8-sig')


def read_data(path):
    LOG.info('Loading %s',path)
    df=pd.read_csv(path,low_memory=False)
    if 'dataset' not in df: raise ValueError('Missing required column: dataset')
    for f in FACTORS:
        if f not in df: df[f]=np.nan
    if 'n_holdouts' not in df: df['n_holdouts']=1
    df['n_holdouts']=pd.to_numeric(df['n_holdouts'],errors='coerce').fillna(1).clip(lower=1)
    def boolnorm(v):
        s=str(v).strip().lower()
        if s in {'true','1','yes','y'}: return 'True'
        if s in {'false','0','no','n'}: return 'False'
        return 'Unknown'
    df['use_cmaes_values']=df['use_cmaes_values'].map(boolnorm)
    for f in ['approach','classification_head','regression_head','dataset']:
        df[f]=df[f].fillna('(missing)').astype(str)
    return df


def metric_columns(df, explicit):
    if explicit:
        absent=[c for c in explicit if c not in df]
        if absent: raise ValueError('Missing metric(s): '+', '.join(absent))
        cols=explicit
    else:
        cols=[c for c in df.columns if c not in EXCLUDE_NUMERIC and c not in FACTORS
              and c not in {'dataset','dataset_variant','probe_signature','timestamp_utc','paper_faithful',
                            'implementation_fidelity','training_objective','heldout_fid','test_function'}
              and (any(k in c.lower() for k in HIGHER_PATTERNS + LOWER_PATTERNS))]
        cols=sorted(cols,key=lambda c:(c not in PREFERRED,PREFERRED.index(c) if c in PREFERRED else c))
    for c in cols: df[c]=pd.to_numeric(df[c],errors='coerce')
    return [c for c in cols if df[c].notna().any()]


def direction(metric, overrides):
    if metric in overrides: return overrides[metric]
    name=metric.lower()
    if any(x in name for x in LOWER_PATTERNS): return 'min'
    return 'max'


def aggregate(df, metrics, factors, weighted=False):
    # summary.csv rows are already aggregated over holdouts; choose row weighting explicitly.
    gb=df.groupby(factors,dropna=False,observed=True) if factors else [((),df)]
    out=[]
    for key,g in gb:
        keys=(key,) if len(factors)==1 else key
        record=dict(zip(factors,keys)) if factors else {}
        record['n_configurations']=len(g)
        record['n_holdouts_total']=int(g['n_holdouts'].sum())
        for m in metrics:
            valid=g[m].notna()
            x=g.loc[valid,m].to_numpy(dtype=float)
            w=g.loc[valid,'n_holdouts'].to_numpy(dtype=float) if weighted else None
            record[m+'__mean']=np.average(x,weights=w) if len(x) else np.nan
            record[m+'__max']=x.max() if len(x) else np.nan
            record[m+'__min']=x.min() if len(x) else np.nan
            record[m+'__std']=x.std(ddof=1) if len(x)>1 else np.nan
            record[m+'__n']=len(x)
        out.append(record)
    return pd.DataFrame(out)


def best_table(df, metrics, extra, overrides):
    output=[]
    for m in metrics:
        g=df[df[m].notna()]
        if g.empty: continue
        maximize=direction(m,overrides)=='max'
        best=g.sort_values(m,ascending=not maximize,kind='stable').iloc[0]
        d={'metric':m,'optimization':direction(m,overrides),'best_value':best[m]}
        for f in extra: d[f]=best.get(f,np.nan)
        d['n_holdouts']=best.get('n_holdouts',np.nan)
        output.append(d)
    return pd.DataFrame(output)


def factor_table(df, factor, metrics, weighted, overrides):
    agg=aggregate(df,metrics,[factor],weighted)
    if agg.empty: return agg
    for m in metrics:
        col=m+'__mean'
        vals=agg[col]
        # rank with proper metric direction, absent values left unranked
        agg[m+'__mean_rank']=vals.rank(ascending=direction(m,overrides)=='min',method='min')
        best_col=m+'__min' if direction(m,overrides)=='min' else m+'__max'
        agg[m+'__best_observed']=agg[best_col]
    return agg.sort_values('n_configurations',ascending=False)


def image_bar(tbl, factor, metric, out, direction_name):
    col=metric+'__mean'
    g=tbl[[factor,col]].dropna().sort_values(col,ascending=(direction_name=='min'))
    if g.empty: return
    labels=g[factor].astype(str).tolist()
    if len(labels)>45:
        LOG.warning('Skipping crowded plot %s / %s (%s levels)',factor,metric,len(labels));return
    fig,ax=plt.subplots(figsize=(10,max(3.3,len(g)*0.34+1)))
    ax.barh(range(len(g)),g[col].values)
    ax.set_yticks(range(len(g)),labels=labels,fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f'{metric} (mean; {direction_name} better)')
    ax.set_title(f'Comparison by {factor}')
    fig.tight_layout()
    fig.savefig(out,dpi=155,bbox_inches='tight')
    plt.close(fig)


def compare_cmaes(df, metrics, overrides, min_pairs):
    # Comparison is meaningful only when all other available configuration dimensions match.
    keys=[c for c in ['dataset_variant','approach','dimension','ppd','classification_head',
                      'regression_head','seed','probe_signature','paper_faithful','implementation_fidelity',
                      'training_objective','embedding_dim'] if c in df.columns]
    tmp=df.copy()
    for k in keys:
        tmp[k]=tmp[k].astype('string').fillna('<NA>')
    paired=[]
    for _,g in tmp.groupby(keys,dropna=False,observed=True):
        yes=g[g['use_cmaes_values']=='True']
        no=g[g['use_cmaes_values']=='False']
        if yes.empty or no.empty: continue
        # Duplicate configs may exist. Average within a side, rather than combinatorial pairing.
        for m in metrics:
            a=yes[m].mean();b=no[m].mean()
            if pd.notna(a) and pd.notna(b):
                d={k:g.iloc[0][k] for k in keys}
                d.update(metric=m,with_cmaes=a,without_cmaes=b,delta=a-b,
                         improvement=(a-b)*(1 if direction(m,overrides)=='max' else -1))
                paired.append(d)
    pairs=pd.DataFrame(paired)
    rows=[]
    for m in metrics:
        if pairs.empty: break
        g=pairs[pairs.metric==m]
        if g.empty:continue
        d=g['improvement'].to_numpy()
        rows.append({'metric':m,'n_matched_pairs':len(g),
                     'mean_delta_with_minus_without':g['delta'].mean(),
                     'mean_improvement_positive_is_better':d.mean(),
                     'median_improvement':np.median(d),'fraction_cmaes_better':np.mean(d>0),
                     'fraction_tied':np.mean(d==0),'sufficient_pairs':len(d)>=min_pairs})
    return pairs,pd.DataFrame(rows)


def html_report(dataset, ddir, metrics, best, factor_tables, pairs_summary, nrows):
    def table(df, max_rows=40):
        if df is None or df.empty: return '<p>No comparable records.</p>'
        return df.head(max_rows).to_html(index=False,escape=True,classes='data',float_format=lambda x:f'{x:.5g}')
    pieces=[f'<h1>{html.escape(str(dataset))}</h1>',
            f'<p>{nrows} configuration rows. Means below are across configurations, not independent samples. '
            'Best observed configurations may overfit selection; see coverage and variability.</p>',
            '<h2>Best configurations by metric</h2>',table(best,200)]
    for f,t in factor_tables.items():
        pieces += [f'<h2>{html.escape(f)}: means and best observed values</h2>',
                   f'<p>Full table: <a href="factor_{slug(f)}.csv">CSV</a></p>',
                   table(t,50)]
        for m in metrics[:3]:
            png=f'{slug(f)}_{slug(m)}.png'
            if (ddir/png).exists():pieces.append(f'<img src="{png}" alt="{html.escape(f)}"/>')
    pieces += ['<h2>CMA-ES paired comparison</h2>',
               '<p>Matched on available configuration identifiers; positive improvement favors CMA-ES. '
               'Unmatched variants are excluded. Do not interpret as causal evidence without design checks.</p>',
               table(pairs_summary,150)]
    css='''body{font-family:system-ui,sans-serif;max-width:1250px;margin:32px auto;padding:0 20px;color:#253142;background:#fff}h1{color:#183a55}h2{margin-top:45px;border-bottom:1px solid #ddd;padding-bottom:8px}table.data{border-collapse:collapse;font-size:12px;display:block;overflow-x:auto;max-width:100%}th,td{padding:7px 10px;border-bottom:1px solid #ddd;white-space:nowrap}th{background:#edf3f8;position:sticky;top:0}tr:nth-child(even){background:#f8fafc}img{max-width:100%;height:auto;display:block;margin:14px 0 24px}p{color:#536375}'''
    (ddir/'report.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>Experiment analysis</title><style>'+css+'</style></head><body>'+''.join(pieces)+'</body></html>',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description='Analyze CMA-ES summary CSVs per dataset.')
    p.add_argument('--input','--csv',type=Path,default=Path('results/summary.csv'))
    p.add_argument('--out',type=Path,default=Path('results/analysis'))
    p.add_argument('--datasets',nargs='*',help='Dataset names (default all found)')
    p.add_argument('--metrics',nargs='+',help='Metrics to analyze (default auto-detected)')
    p.add_argument('--minimize',nargs='*',default=[],help='Explicit metrics to minimize')
    p.add_argument('--maximize',nargs='*',default=[],help='Explicit metrics to maximize')
    p.add_argument('--weight-by-holdouts',action='store_true',help='Weight configuration means by n_holdouts (not recommended unless desired)')
    p.add_argument('--min-pairs',type=int,default=5)
    p.add_argument('--plots-per-factor',type=int,default=3)
    a=p.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',datefmt='%H:%M:%S')
    a.out.mkdir(parents=True,exist_ok=True)
    df=read_data(a.input)
    metrics=metric_columns(df,a.metrics)
    if not metrics:raise ValueError('No numeric metric columns found. Provide --metrics explicitly.')
    overrides={m:'min' for m in a.minimize}|{m:'max' for m in a.maximize}
    dataset_values=a.datasets if a.datasets else sorted(df['dataset'].unique())
    LOG.info('Found %d rows, %d metrics, %d datasets',len(df),len(metrics),len(dataset_values))
    overall=[]
    for di,dataset in enumerate(dataset_values,1):
        sub=df[df['dataset']==dataset].copy()
        if sub.empty:LOG.warning('Dataset %s missing, skipping',dataset);continue
        ddir=a.out/slug(dataset);ddir.mkdir(parents=True,exist_ok=True)
        LOG.info('[%d/%d] Dataset %s: %d configurations',di,len(dataset_values),dataset,len(sub))
        factors=[f for f in FACTORS if sub[f].nunique(dropna=True)>1]
        fullcols=[c for c in ['dataset_variant','approach','dimension','ppd','classification_head',
                              'regression_head','use_cmaes_values','seed','probe_signature'] if c in sub.columns]
        best=best_table(sub,metrics,fullcols,overrides)
        safe_csv(best,ddir/'best_by_metric.csv')
        tables={}
        for factor in factors:
            LOG.info('  comparing %s (%d levels)',factor,sub[factor].nunique())
            tab=factor_table(sub,factor,metrics,a.weight_by_holdouts,overrides)
            tables[factor]=tab
            safe_csv(tab,ddir/f'factor_{slug(factor)}.csv')
            for m in metrics[:max(a.plots_per_factor,0)]:
                image_bar(tab,factor,m,ddir/f'{slug(factor)}_{slug(m)}.png',direction(m,overrides))
        pairs,ps=compare_cmaes(sub,metrics,overrides,a.min_pairs)
        safe_csv(pairs,ddir/'cmaes_matched_pairs.csv')
        safe_csv(ps,ddir/'cmaes_paired_summary.csv')
        if 'approach' in sub and 'ppd' in sub:
            for m in metrics[:3]:
                pv=sub.pivot_table(index='approach',columns='ppd',values=m,aggfunc='mean')
                if not pv.empty:pv.to_csv(ddir/f'approach_x_ppd_{slug(m)}.csv')
        html_report(dataset,ddir,metrics,best,tables,ps,len(sub))
        for _,r in best.iterrows():overall.append({'dataset':dataset,**r.to_dict()})
        LOG.info('  saved: %s',ddir/'report.html')
    safe_csv(pd.DataFrame(overall),a.out/'all_datasets_best_by_metric.csv')
    (a.out/'metric_directions.csv').write_text('metric,better\n'+''.join(f'{m},{direction(m,overrides)}\n' for m in metrics),encoding='utf-8')
    LOG.info('DONE. Open report.html in each dataset folder under %s',a.out)

if __name__=='__main__':main()
