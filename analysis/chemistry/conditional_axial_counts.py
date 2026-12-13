"""Reproduce marginal and cluster-3705 conditional axial-contact counts."""
import argparse
import pandas as pd
ap=argparse.ArgumentParser();ap.add_argument('--assignments',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
d=pd.read_csv(args.assignments)
rows=[]
for scope,x in [('all',d),('cluster_3705',d[d.source_metal_cluster==3705])]:
    for group,g in x.groupby('group',sort=False):
        n=len(g); present=(g.vacant_axial_probe_connected_sites_fine>0).sum()
        rows.append(dict(scope=scope,group=group,n=n,present=int(present),present_fraction=present/n))
pd.DataFrame(rows).to_csv(args.output,index=False)
