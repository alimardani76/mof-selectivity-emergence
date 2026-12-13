"""Re-evaluate a weighted panel of archived field nodes with native RASPALIB."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc

import os
ROOT = Path(os.environ["MOF_REPLAY_ROOT"]).resolve()
OUT = Path(os.environ.get("MOF_ACCESSIBILITY_OUTPUT", "generated/molecular_accessibility")).resolve()
P4 = Path(os.environ["MOF_SWITCHING_ARCHIVE"]).resolve()
sys.path.insert(0, str(P4))
from backend import load


def main():
    alias = "M029"
    rec = json.loads((OUT/f"{alias}_normalization.json").read_text())
    with np.load(ROOT / rec["field"] / "field.npz") as field:
        # RASPA3 positions are Cartesian. Arrays in this archive use the unit cell.
        frac = field["fractional_coordinates"].reshape(-1,3)
        cell = field["unit_cell_vectors_A"]
        log_weight = field["log_weight"].ravel()
    total = logsumexp(log_weight)
    weights = np.exp(log_weight-total)
    top = np.argsort(weights)[-31:][::-1]
    remainder = weights.copy()
    remainder[top] = 0
    mass = remainder.sum()
    # Probability-proportional-to-weight systematic samples of the remaining field.
    # Duplicate nodes are allowed and carry the corresponding multiplicity.
    diffuse = np.searchsorted(np.cumsum(remainder)/mass, (np.arange(16)+.5)/16)
    nodes = [(int(i), "top_exact", weights[i]) for i in top]
    nodes.extend((int(i), "rest_PPS", mass/16) for i in diffuse)
    engine = load()["FixedPositionEnergy"](alias,"CO2","full")
    assert np.allclose(cell,engine.unit_cell,atol=1e-10,rtol=0)
    assert engine.temperature == 298
    target = OUT/"M029_field_calibration.csv"
    fields = ["node","stratum","normalization_weight","archived_lnB","lnB_16384","lnB_32768",
              "lnB_repeat_32768","periodic_log_difference"]
    prior = list(csv.DictReader(target.open())) if target.exists() else []
    completed = {int(row["node"]):row for row in prior}
    by_node = {}
    for seed in (176392, 841903):
        x = qmc.Sobol(2, scramble=True, seed=seed).random_base2(15)
        z = x[:,0]
        phi = 2*np.pi*x[:,1]
        r = np.sqrt(1-z*z)
        by_node[seed] = np.column_stack((r*np.cos(phi), r*np.sin(phi),z))
    for index,(i,stratum,weight) in enumerate(nodes):
        if index < len(prior):
            continue
        fresh = i not in completed
        if fresh:
            c = frac[i] @ cell
            a,b = [engine.log_weights(c, axes) for axes in by_node.values()]
            values = [logsumexp(a[:16384])-np.log(16384), logsumexp(a)-np.log(32768),
                      logsumexp(b)-np.log(32768)]
            axes = by_node[176392][:32]
            periodic = float(np.max(abs(engine.log_weights(c+engine.unit_cell[1],-axes)
                                        -engine.log_weights(c,axes))))
            # Compare log means at stored scalar normalization, using no node rescaling.
            row = dict(node=i,stratum=stratum,normalization_weight=weight,archived_lnB=log_weight[i],
                       lnB_16384=values[0],lnB_32768=values[1],lnB_repeat_32768=values[2],
                       periodic_log_difference=periodic)
            completed[i] = row
        else:
            row = dict(completed[i], stratum=stratum, normalization_weight=weight)
        with target.open("a",newline="") as file:
            writer = csv.DictWriter(file,fieldnames=fields)
            if index == 0:
                writer.writeheader()
            writer.writerow(row)
        print(i, stratum, row["archived_lnB"], row["lnB_32768"], flush=True)
    rows = list(csv.DictReader(target.open()))
    assert len(rows)==len(nodes)
    w = np.array([float(row["normalization_weight"]) for row in rows])
    archived = np.array([float(row["archived_lnB"]) for row in rows])
    diffs = np.array([[float(row[k]) for k in fields[4:7]] for row in rows])-archived[:,None]
    ratio = (np.exp(diffs)*w[:,None]).sum(axis=0)
    gate = dict(alias=alias, coarse_field_mean_B=np.exp(total-np.log(len(frac))), calibrated_to_archive_ratios=ratio.tolist(),
                top31_exact_fraction=float(weights[top].sum()), n_remainder_PPS=16,
                max_abs_node_log_difference=float(np.max(abs(diffs[:,1:]))),
                passed=bool(np.all(abs(ratio[1:]-1)<.01)),
                comparison="Weighted stratified reproduction of coarse field, one-percent aggregate gate; does not eliminate spatial quadrature bias.",
                native_provenance=engine.provenance, seeds=[176392,841903])
    (OUT/"M029_field_calibration.json").write_text(json.dumps(gate,indent=2))


if __name__ == "__main__":
    if "native" in sys.argv:
        main()
    else:
        from run import NATIVE, native_env
        env = native_env()
        env["TEMP"] = env["TMP"] = str(OUT)
        subprocess.run([str(NATIVE), str(Path(__file__)), "native"],env=env,check=True)
