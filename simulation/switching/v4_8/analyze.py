"""Direct M12 cross-energies and M59 switching, paired block jackknife + seed uncertainty."""
import numpy as np,pandas as pd
from scipy.special import logsumexp
from scipy.stats import t
from run import LAM,ALIASES,SEEDS,GASES,CHUNK,N,read_trace

def moments(x):
    u=x[:,0];d=x[:,1];safe=np.where(np.isfinite(u),u,0.)
    # Per-lambda global scale for stable block sums. Each row is one block of common poses.
    q=[];scales=[]
    for l in LAM:
        lp=-u-l*d;shift=float(np.max(lp));w=np.exp(lp-shift);scales.append(shift)
        vals=[w,w*d,w*safe,w*w]
        q.append(np.stack([v.reshape(-1,CHUNK).sum(axis=1) for v in vals],axis=-1))
    return np.stack(q,axis=1),np.array(scales)

def evaluate(s,sc,n):
    # s dimensions lambda x moments; normalized weights and log mean B.
    z=s[:,0];logB=sc+np.log(z/n);md=s[:,1]/z;mu=s[:,2]/z;dl=logB-logB[0];direct=-LAM*md[0];kl=dl-direct;reverse=-dl-LAM*md
    return dict(logB=logB,logB_change=dl,direct=direct,KL_forward=kl,KL_reverse=reverse,mean_delta_under_WCA=np.repeat(md[0],len(LAM)),mean_delta_under_lambda=md,mean_WCA_under_WCA=np.repeat(mu[0],len(LAM)),mean_LJ_under_WCA=np.repeat(mu[0]+md[0],len(LAM)),mean_WCA_under_lambda=mu,mean_LJ_under_lambda=mu+md,ESS=z*z/s[:,3])

def gas_stats(x):
    q,sc=moments(x);s=q.sum(axis=0);n=len(x);m=evaluate(s,sc,n)
    u=x[:,0];d=x[:,1];lp0=-u-logsumexp(-u);p0=np.exp(lp0);valid=p0>0
    kls=[];bcs=[];maxw=[];rev=[]
    for l in LAM:
        lp=-u-l*d;lp-=logsumexp(lp);p=np.exp(lp);mask=p>0
        kls.append(np.dot(p0[valid],lp0[valid]-lp[valid]));rev.append(np.dot(p[mask],lp[mask]-lp0[mask]));bcs.append(np.exp(logsumexp((lp0+lp)/2)));maxw.append(p.max())
    m['KL_direct_check']=np.array(kls);m['KL_reverse_direct_check']=np.array(rev);m['identity_residual']=m['KL_forward']-m['KL_direct_check'];m['reverse_residual']=m['KL_reverse']-m['KL_reverse_direct_check'];m['BC']=np.array(bcs);m['max_weight_fraction']=np.array(maxw)
    if max(abs(m['identity_residual']).max(),abs(m['reverse_residual']).max())>1e-8 or min(m['KL_forward'].min(),m['KL_reverse'].min())<-1e-9:raise ValueError('KL consistency failure')
    jk=[evaluate(s-block,sc,n-CHUNK) for block in q]
    # Half comparison retains the paired block structure and uses all available poses.
    half=[]
    for v in np.split(q,2):
        sub=v.sum(axis=0);half.append((evaluate(sub,sc,n//2),[evaluate(sub-b,sc,n//2-CHUNK) for b in v]))
    return m,jk,half

def select(c,n):
    base=c['logB'][0]-n['logB'][0];L=c['logB']-n['logB'];direct=c['direct']-n['direct'];redis=c['KL_forward']-n['KL_forward'];return dict(L=L,tangent=base+direct,redistribution=redis,direct=direct,identity=L-(base+direct+redis))

def jk_se(x):
    x=np.array(x);k=len(x);return np.sqrt((k-1)/k*np.sum((x-x.mean(axis=0))**2,axis=0))
def sign(lo,hi):return 'CO2' if lo>0 else ('N2' if hi<0 else 'unresolved')
def analyze(out):
    from pathlib import Path
    out=Path(out);dest=out/'deliverables';dest.mkdir(exist_ok=True)
    gasrows=[];seedrows=[];final=[];gasfinal=[]
    # Prespecified inferential family: both actual and tangent at .10 and .20, all eight.
    critical=t.ppf(1-.05/(2*32),2);marginal=t.ppf(.975,2)
    for a in ALIASES:
        allsel=[];allse=[];allgas={g:[] for g in GASES};allgas_se={g:[] for g in GASES};half=[];halfz=[]
        for s in SEEDS:
            stats={g:gas_stats(read_trace(out,a,s,g)) for g in GASES}
            for g,(m,j,h) in stats.items():
                allgas[g].append(m);allgas_se[g].append({k:jk_se([x[k] for x in j]) for k in j[0]})
                for i,l in enumerate(LAM):gasrows.append(dict(alias=a,seed=s,gas=g,lambda_value=l,**{k:v[i] for k,v in m.items()}))
            c,cj,ch=stats['CO2'];n,nj,nh=stats['N2'];m=select(c,n);j=[select(x,y) for x,y in zip(cj,nj)];se={k:jk_se([x[k] for x in j]) for k in m};h=[select(x[0],y[0]) for x,y in zip(ch,nh)];half.append(h[0]['L']-h[1]['L']);allsel.append(m);allse.append(se)
            hz=[]
            for k,(u,v) in enumerate([(ch,nh),(ch,None),(nh,None)]):
                if v is not None:
                    vals=[select(x[0],y[0])['L'] for x,y in zip(u,v)];errors=[jk_se([select(p,q)['L'] for p,q in zip(x[1],y[1])]) for x,y in zip(u,v)]
                else:
                    vals=[x[0]['logB'] for x in u];errors=[jk_se([p['logB'] for p in x[1]]) for x in u]
                delta=np.abs(vals[0]-vals[1]);den=np.hypot(*errors);hz.append(np.divide(delta,den,out=np.where(delta>0,np.inf,0.),where=den>0))
            halfz.append(np.max(hz,axis=0))
            for i,l in enumerate(LAM):seedrows.append(dict(alias=a,seed=s,lambda_value=l,**{k:v[i] for k,v in m.items()},**{'SE_block_'+k:v[i] for k,v in se.items()},half_difference=h[0]['L'][i]-h[1]['L'][i],half_guard_z=halfz[-1][i],CO2_ESS=c['ESS'][i],N2_ESS=n['ESS'][i],CO2_max_weight=c['max_weight_fraction'][i],N2_max_weight=n['max_weight_fraction'][i]))
        for g in GASES:
            for i,l in enumerate(LAM):
                row=dict(alias=a,gas=g,lambda_value=l)
                for k in allgas[g][0]:
                    vals=np.array([x[k][i] for x in allgas[g]]);row[k]=vals.mean()
                    if k in allgas_se[g][0]:row['SE_'+k]=max(vals.std(ddof=1)/np.sqrt(3),np.linalg.norm([x[k][i] for x in allgas_se[g]])/3)
                gasfinal.append(row)
        for i,l in enumerate(LAM):
            row=dict(alias=a,lambda_value=l,CO2_min_seed_ESS=min(x['ESS'][i] for x in allgas['CO2']),N2_min_seed_ESS=min(x['ESS'][i] for x in allgas['N2']),CO2_max_weight_fraction=max(x['max_weight_fraction'][i] for x in allgas['CO2']),N2_max_weight_fraction=max(x['max_weight_fraction'][i] for x in allgas['N2']),max_abs_half_L_difference=max(abs(x[i]) for x in half),max_half_guard_z=max(x[i] for x in halfz))
            for k in ('L','tangent','direct','redistribution'):
                v=np.array([x[k][i] for x in allsel]);b=np.linalg.norm([x[k][i] for x in allse])/3;bt=v.std(ddof=1)/np.sqrt(3);se=max(b,bt);row.update({k:v.mean(),k+'_SE':se,k+'_SE_block':b,k+'_SE_between':bt,k+'_lo':v.mean()-marginal*se,k+'_hi':v.mean()+marginal*se})
                if k in ('L','tangent'):
                    row[k+'_point_sign']=sign(row[k+'_lo'],row[k+'_hi'])
                    if l in (.1,.2):row.update({k+'_family_lo':v.mean()-critical*se,k+'_family_hi':v.mean()+critical*se,k+'_family_sign':sign(v.mean()-critical*se,v.mean()+critical*se)})
            row['precision_flag']=bool(min(row['CO2_min_seed_ESS'],row['N2_min_seed_ESS'])<1000 or max(row['CO2_max_weight_fraction'],row['N2_max_weight_fraction'])>.01 or row['L_SE']>.10 or row['max_half_guard_z']>4.5)
            row['opposite_family_signs']=bool(not row['precision_flag'] and l in (.1,.2) and {row.get('L_family_sign'),row.get('tangent_family_sign')}=={'CO2','N2'})
            final.append(row)
        print('Analyzed',a,flush=True)
    pd.DataFrame(gasrows).to_csv(dest/'M12_gas_seed.csv',index=False);pd.DataFrame(gasfinal).to_csv(dest/'M12_cross_energies.csv',index=False);pd.DataFrame(seedrows).to_csv(dest/'M12_M59_seed_selectivity.csv',index=False)
    f=pd.DataFrame(final);f.to_csv(dest/'M12_M59_selectivity.csv',index=False)
    f[f.lambda_value.isin([.1,.2])].to_csv(dest/'M12_M59_decision.csv',index=False)
    # Explicit sampled brackets only; no interpolation and no uniqueness claim.
    brackets=[]
    for a,frame in f.groupby('alias'):
        frame=frame.sort_values('lambda_value');row={'alias':a}
        for k in ('L','tangent'):
            def find(kind):
                valid=frame if kind=='point' else frame[frame.lambda_value.isin([.1,.2])];pairs=[]
                for (_,r),(_,s) in zip(list(valid.iterrows())[:-1],list(valid.iterrows())[1:]):
                    if not r.precision_flag and not s.precision_flag and r[k+'_'+kind+'_sign']=='N2' and s[k+'_'+kind+'_sign']=='CO2':pairs.append(f'{r.lambda_value:.2f}–{s.lambda_value:.2f}')
                return '; '.join(pairs) if pairs else 'unresolved'
            row[k+'_pointwise_bracket']=find('point');row[k+'_family_bracket_010_020']=find('family')
        brackets.append(row)
    pd.DataFrame(brackets).to_csv(dest/'M59_crossing_brackets.csv',index=False)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(12,6),sharex=True)
    for ax,(a,frame) in zip(axes.flat,f.groupby('alias')):
        x=frame.lambda_value.to_numpy();ax.axhline(0,color='.55',lw=.8);ax.plot(x,frame.L,'o-',label='Actual',ms=3);ax.fill_between(x,frame.L_lo,frame.L_hi,alpha=.16);ax.plot(x,frame.tangent,'s--',label='WCA tangent',ms=3);ax.fill_between(x,frame.tangent_lo,frame.tangent_hi,alpha=.16);ax.set_title(a);ax.set_xlim(0,1)
    axes[0,0].legend(frameon=False,fontsize=8);fig.supxlabel('Attraction coupling λ');fig.supylabel('ln(CO₂/N₂ selectivity)');fig.tight_layout();fig.savefig(dest/'M12_M59_switching.pdf');fig.savefig(dest/'M12_M59_switching.png',dpi=220);plt.close(fig)
    print('Complete: ',dest,flush=True)
