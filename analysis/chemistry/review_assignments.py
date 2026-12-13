"""Reinspect chemically ambiguous SBU candidates and retain exact local contacts."""
import csv
import json
from pathlib import Path

import gemmi
import numpy as np

from chemistry import OUT, ROOT, IMAGE, bonds, linker_motifs, read_geometry, table


def main():
    rows = []
    records = [json.loads(line) for line in (OUT/"framework_evidence.jsonl").read_text().splitlines()]
    model_cases = {"M029","M085","M084","M201","M001"}
    for r in records:
        unresolved = any(m["SBU"]=="unresolved_SBU" for m in r["metals"])
        if not unresolved and r["alias"] not in model_cases:
            continue
        path = ROOT/r["cif"]
        cell, frac, labels = read_geometry(path)
        frac %= 1.
        block = gemmi.cif.read_file(str(path)).sole_block()
        elems = list(block.find_values("_atom_site_type_symbol"))
        cov, coord, near = bonds(frac,cell,elems,0.)
        motifs, coo = linker_motifs(cov,coord,elems)
        ring_atoms = {i for ids in motifs["azole_ring"] for i in ids}
        for metal in r["metals"]:
            m = labels.index(metal["site"])
            vectors = np.array([((frac[j]+s-frac[m])@cell)/d for j,s,d in coord[m]])
            angles = np.degrees(np.arccos(np.clip((vectors@vectors.T)[np.triu_indices(len(vectors),1)],-1,1)))
            nearby = []
            if unresolved:
                # Extend inspected contact distances for unresolved cases only.
                for j,e in enumerate(elems):
                    if e in {"Co","Ni"}:
                        d = np.linalg.norm((frac[j]+IMAGE-frac[m])@cell,axis=1)
                        nearby.extend([(labels[j], float(x)) for x in d if 1e-4 < x <= 4.3])
            rows.append(dict(alias=r["alias"],cif_sha256=r["cif_sha256"],metal=metal["site"],
                             assignment=metal["SBU"],axial=metal["axial"],
                             note=("outside registered structural criteria" if unresolved
                                   else "representative labelled bond and geometry check"),
                             nearest_donors="|".join(f"{labels[j]}:{d:.5f}" for j,s,d in coord[m]),
                             donor_angles_deg="|".join(f"{x:.4f}" for x in angles),
                             N_donors_in_recognized_azole_rings=sum(j in ring_atoms and elems[j]=="N" for j,s,d in coord[m]),
                             near_other_metals_within_4p3A="|".join(f"{j}:{d:.5f}" for j,d in sorted(nearby)),
                             fine_connected_contacts=metal["probe"][1]["connected"],
                             fine_connected_axial_contacts=metal["probe"][1]["connected_axial"]))
    table(OUT/"reviewed_metal_assignments.csv",rows)
    r = next(r for r in records if r["alias"]=="M201")
    assert r["mof_id"].endswith("_COOH")
    assert r["features"]["pendant_carboxylic_acid"]["status"]=="present"
    cell, frac, labels = read_geometry(ROOT/r["cif"])
    block = gemmi.cif.read_file(str(ROOT/r["cif"])).sole_block()
    elems = list(block.find_values("_atom_site_type_symbol"))
    cov,coord,_ = bonds(frac%1.,cell,elems,0.)
    groups = []
    for c,oa,ob in r["features"]["pendant_carboxylic_acid"]["evidence"]:
        i, a, b = [labels.index(x) for x in (c,oa,ob)]
        groups.append(dict(alias="M201",mof_id=r["mof_id"],carbon=c,oxygens=[oa,ob],
                           CO_distances_A={labels[j]:d for j,s,d in cov[i] if j in (a,b)},
                           OH_distances_A={labels[j]:d for o in (a,b) for j,s,d in cov[o] if elems[j]=="H"},
                           O_metal_donors=sum(len(coord[j]) for j in (a,b)),cif_sha256=r["cif_sha256"]))
    (OUT/"M201_pendant_acid_check.json").write_text(json.dumps(groups,indent=2))


if __name__=="__main__":
    main()
