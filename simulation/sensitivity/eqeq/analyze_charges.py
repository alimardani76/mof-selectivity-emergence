"""Use the published charge-switching uncertainty convention for one alternate charge scheme."""
import math
import sys

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t

from charge_runner import OUT, ROOT, N, BLOCK, PANEL, SEEDS, trace, sha, read

from analyze import aggregate, single, write

GASES = ("CO2","N2")


def mean_se(vector):
    a = np.asarray(vector)
    return a.std(ddof=1)/math.sqrt(len(a))


def interval(v, se, family=1):
    w = t.ppf(1-.05/(2*family),2)*se
    return v-w, v+w


def effect(by_state, logw, expression, gas=None):
    u = np.zeros(N)
    m = 0.
    for code, coeff in expression.items():
        if gas is None:
            m += coeff*by_state[code]["L"]
            values = np.exp(logw[code]-logsumexp(logw[code],axis=1)[:,None]+math.log(N))
            u += coeff*(values[0]-values[1])
        else:
            i = GASES.index(gas)
            m += coeff*by_state[code]["gas"][gas]["logB"]
            w = logw[code][i]
            u += coeff*np.exp(w-logsumexp(w)+math.log(N))
    return dict(value=m, SE_raw=mean_se(u), SE_10k_block=mean_se(u.reshape(-1,BLOCK).mean(axis=1)))


def effects_summary(items):
    v = [x["value"] for x in items]
    se_seed = mean_se(v)
    se_raw = np.linalg.norm([x["SE_raw"] for x in items])/len(items)
    se_block = np.linalg.norm([x["SE_10k_block"] for x in items])/len(items)
    return dict(mean=np.mean(v),SE=max(se_seed,se_raw,se_block),
                SE_between=se_seed,SE_within_raw=se_raw,SE_within_10k_block=se_block)


def sign(lo, hi):
    return "CO2" if lo > 0 else "N2" if hi < 0 else "unresolved"


def main():
    gases,states,seed_effects,effects,frameworks,overlaps = [],[],[],[],[],[]
    for alias in PANEL:
        jobs = [OUT/f"{alias}_s{s}_trace.json" for s in SEEDS]
        if not all(p.is_file() for p in jobs):
            continue
        by_seed, e_by_seed = [], []
        for seed,job in zip(SEEDS,jobs):
            manifest = read(job)
            folder, source, (_, energy, wca) = trace(alias,seed)
            aq_file = ROOT/manifest["local_trace"]
            assert sha(aq_file)==manifest["sha256"]
            assert source["pose_sha256"]==manifest["pose_sha256"]
            c_alt = np.load(aq_file,mmap_mode="r")
            c_base = energy[:,:,1]
            lj = energy[:,:,0]
            logw = {"00":-wca,"10":-lj,"b01":-wca-c_base,"b11":-lj-c_base,
                    "a01":-wca-c_alt,"a11":-lj-c_alt}
            values = {code:single(w) for code,w in logw.items()}
            for code,result in values.items():
                for gas,stats in result["gas"].items():
                    i = GASES.index(gas)
                    halves = [float(logsumexp(w)-math.log(N//2)) for w in np.split(logw[code][i],2)]
                    gases.append(dict(alias=alias,seed=seed,model={"b":"REPEAT","a":"EQeq"}.get(code[0],"neutral"),
                                      state=code[-2:],gas=gas,**stats,logB_half1=halves[0], logB_half2=halves[1],
                                      SE_L_raw=result["SE_L_raw"],SE_L_block10k=result["SE_L_block10k"],
                                      L=result["L"],L_half1=result["half_L"][0],L_half2=result["half_L"][1]))
            names = {
                "REPEAT_E0":{"b01":1,"00":-1}, "REPEAT_E1":{"b11":1,"10":-1},
                "REPEAT_I":{"b11":1,"10":-1,"b01":-1,"00":1},
                "EQeq_E0":{"a01":1,"00":-1}, "EQeq_E1":{"a11":1,"10":-1},
                "EQeq_I":{"a11":1,"10":-1,"a01":-1,"00":1},
                "delta_E0":{"a01":1,"b01":-1}, "delta_E1":{"a11":1,"b11":-1},
                "delta_I":{"a11":1,"b11":-1,"a01":-1,"b01":1},
            }
            all_effects = {(label,g):effect(values,logw,coeff,g) for label,coeff in names.items()
                           for g in (None,*GASES)}
            for (label,g),row in all_effects.items():
                seed_effects.append(dict(alias=alias,seed=seed,effect=label,observable=g or "log_selectivity",**row))
            e_by_seed.append(all_effects)
            for x,y in (("b01","a01"),("b11","a11"),("00","b01"),("00","a01"),("10","b11"),("10","a11")):
                for i,gas in enumerate(GASES):
                    a,b = logw[x][i],logw[y][i]
                    bc = np.exp(logsumexp(.5*(a+b))-.5*(logsumexp(a)+logsumexp(b)))
                    overlaps.append(dict(alias=alias,seed=seed,gas=gas,left=x,right=y,BC=bc))
            by_seed.append(values)
        quality = {}
        sign01 = {}
        for code in by_seed[0]:
            runs = [r[code] for r in by_seed]
            agg = aggregate(runs)
            lo,hi = interval(agg["L"],agg["SE"],16)
            point_lo,point_hi = interval(agg["L"],agg["SE"])
            rec = dict(alias=alias,code=code,L=agg["L"],SE_L=agg["SE"],
                       SE_between=agg["SE_between"],SE_within_raw=agg["SE_within_raw"],
                       SE_within_block10k=agg["SE_within_block10k"],half_z=agg["half_z"],
                       CI95_lower=point_lo,CI95_upper=point_hi,CI95_family16_lower=lo,CI95_family16_upper=hi,
                       family16_sign=sign(lo,hi),precision_pass=agg["precision_pass"],reason=agg["unresolved"])
            for gas in GASES:
                rec[f"{gas}_pooled_ESS"] = agg["pooled_ESS"][gas]
                rec[f"{gas}_min_seed_ESS"] = min(x["gas"][gas]["ESS"] for x in runs)
                rec[f"{gas}_max_normalized_single_pose_weight"] = max(x["gas"][gas]["max_weight_fraction"] for x in runs)
            quality[code] = agg["precision_pass"]
            sign01[code] = sign(lo,hi) if quality[code] else "unresolved"
            states.append(rec)
        for label,g in e_by_seed[0]:
            ev = effects_summary([r[label,g] for r in e_by_seed])
            family = 15 if label.startswith("delta_") else 8
            lo,hi = interval(ev["mean"],ev["SE"])
            flo,fhi = interval(ev["mean"],ev["SE"],family)
            relevant = names[label]
            effects.append(dict(alias=alias,effect=label,observable=g or "log_selectivity",
                                **ev,CI95_lower=lo,CI95_upper=hi,family_size=family,
                                family_lower=flo,family_upper=fhi,
                                model_precision_pass=all(quality[x] for x in relevant),
                                inherited_baseline_full_tail=(alias=="M085" and "b11" in relevant)))
        verdict = ("unresolved" if "unresolved" in (sign01["b01"],sign01["a01"]) else
                   "retained" if sign01["b01"]==sign01["a01"] else "changed")
        frameworks.append(dict(alias=alias,L00_sign=sign01["00"],repeat_charge_first_sign=sign01["b01"],
                               eqeq_charge_first_sign=sign01["a01"],verdict=verdict,
                               original_full_precision_pass=quality["b11"],EQeq_full_precision_pass=quality["a11"],
                               baseline_full_tail_unresolved=alias=="M085"))
        print(alias,verdict,flush=True)
    if frameworks:
        for name,rows in (("gas_by_seed.csv",gases),("state_summary.csv",states),("seed_effects.csv",seed_effects),
                          ("effects_summary.csv",effects),("case_outcomes.csv",frameworks),("overlap.csv",overlaps)):
            write(OUT/name,rows)
    print(f"{len(frameworks)} of {len(PANEL)} charge framework analyses complete.",flush=True)


if __name__ == "__main__":
    main()
