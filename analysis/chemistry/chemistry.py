"""Periodic structure assignment and connected spherical probe contacts on 238 CIFs."""
import csv
import itertools
import json
import math
from pathlib import Path

import gemmi
from numba import njit
import numpy as np
from scipy.spatial import cKDTree

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simulation/accessibility"))
from accessibility import axes_mesh, build, padded, read_geometry, sha, table, translate, clear

import os
ROOT = Path(os.environ.get("MOF_REPOSITORY", ".")).resolve()
OUT = Path(os.environ.get("MOF_CHEMISTRY_OUTPUT", "generated/chemistry")).resolve()
SOURCE = ROOT
META = ROOT/"data/structural/cohort_metadata_join.csv"
METALS = {"Co", "Ni"}
IMAGE = np.array(list(itertools.product((-1,0,1), repeat=3)))
CORNERS = np.array(list(itertools.product((0,1), repeat=3)))
CAPS = {tuple(sorted(pair)): limit for pair,limit in {
    ("C","C"):1.71, ("C","N"):1.65, ("C","O"):1.64, ("C","H"):1.25, ("C","F"):1.58,
    ("C","Cl"):1.95, ("N","N"):1.63, ("N","H"):1.24, ("N","O"):1.60, ("O","H"):1.20,
    ("O","O"):1.60, ("C","S"):1.98, ("S","O"):1.78,
}.items()}
FEATURES = ("coordinating_carboxylate", "pendant_carboxylic_acid", "pyridyl", "diazine_ring",
            "azole_ring", "terminal_methyl", "alkoxy", "ether", "phenolic_hydroxyl",
            "primary_amine", "aryl_halide", "nitrile")


def bonds(frac, cell, elems, offset):
    n = len(elems)
    xyz = frac @ cell
    extended = ((frac[None,:,:]+IMAGE[:,None,:]) @ cell).reshape(-1,3)
    neighbors = cKDTree(extended).query_ball_point(xyz, 3.08)
    cov = [[] for _ in elems]
    coord = [[] for _ in elems]
    close_metals = [[] for _ in elems]
    for i, site in enumerate(neighbors):
        for index in site:
            j, shift = index%n, tuple(map(int,IMAGE[index//n]))
            if j == i and shift == (0,0,0):
                continue
            d = float(np.linalg.norm(extended[index]-xyz[i]))
            e, f = elems[i], elems[j]
            contact = (j, shift, d)
            if e in METALS and f in METALS and 2.0 < d <= 3.08:
                close_metals[i].append(contact)
            if e in METALS and f in {"N","O"} and 1.65 < d <= 2.45+offset:
                coord[i].append(contact)
            elif f in METALS and e in {"N","O"} and 1.65 < d <= 2.45+offset:
                coord[i].append(contact)
            if e not in METALS and f not in METALS and .69 < d <= CAPS.get(tuple(sorted((e,f))),0.)+offset:
                cov[i].append(contact)
    return cov, coord, close_metals


def graph_key(cov,coord):
    return tuple(tuple(sorted((v,s) for v,s,_ in row)) for row in cov+coord)


def chordless_rings(cov, elems):
    rings = set()
    def explore(path, shifts, lengths):
        last, start = path[-1], path[0]
        for j,s,d in cov[last]:
            if not (elems[j] in {"C","N","O","S"} and 1.22 < d < 1.52):
                continue
            step = shifts[-1] + s
            if j == start and len(path) in (5,6) and np.all(step==0):
                if np.mean(lengths+[d]) <= 1.46:
                    if all(not any(v in path and v not in (path[k-1],path[(k+1)%len(path)])
                                   for v,_,_ in cov[i]) for k,i in enumerate(path)):
                        rings.add(tuple(sorted(path)))
            if j > start and j not in path and len(path)<6:
                explore(path+[j], shifts+[step], lengths+[d])
    for i,e in enumerate(elems):
        if e in {"C","N","O","S"}:
            explore([i],[np.zeros(3,dtype=int)],[])
    return sorted(rings)


def linker_components(cov, coord, elems, labels):
    seen = set()
    rows = []
    for start,e in enumerate(elems):
        if e in METALS or start in seen:
            continue
        images = {start:np.zeros(3,dtype=int)}
        sites = [start]
        winding = False
        for u in sites:
            for v,shift,_ in cov[u]:
                image = images[u]+shift
                if v not in images:
                    images[v] = image
                    sites.append(v)
                elif np.any(image!=images[v]):
                    winding = True
        seen.update(sites)
        if not any(coord[i] for i in sites):
            continue
        species = sorted({elems[i] for i in sites})
        formula = "".join(f"{e}{sum(elems[i]==e for i in sites)}" for e in species)
        rows.append(dict(formula=formula, periodic_polymeric=winding,
                         atom_labels=[labels[i] for i in sorted(sites)],
                         resolved_indices=sorted(sites)))
    return rows


def linker_motifs(cov,coord,elems):
    pairs = {key:[] for key in FEATURES}
    coo = {}
    rings = chordless_rings(cov,elems)
    ring_sites = {i for ring in rings for i in ring}
    for ring in rings:
        ns = sum(elems[i]=="N" for i in ring)
        if len(ring)==6 and ns in (1,2) and all(elems[i] in ("C","N") for i in ring):
            pairs["pyridyl" if ns==1 else "diazine_ring"].append(ring)
        if len(ring)==5 and ns>=1 and all(elems[i] in ("C","N") for i in ring):
            pairs["azole_ring"].append(ring)
    for i,e in enumerate(elems):
        nb = cov[i]
        xs = [elems[j] for j,_,_ in nb]
        if e=="C" and sorted(xs) in [["C","O","O"],["H","O","O"],["N","O","O"]]:
            o = [(j,s) for j,s,d in nb if elems[j]=="O" and 1.15<d<1.38]
            if len(o)==2:
                coo[i] = o
                if any(coord[j] for j,_ in o):
                    pairs["coordinating_carboxylate"].append((i,o[0][0],o[1][0]))
                elif sum(elems[m]=="H" for j,_ in o for m,_,_ in cov[j])==1:
                    pairs["pendant_carboxylic_acid"].append((i,o[0][0],o[1][0]))
        if e=="C" and sorted(xs)==["C","H","H","H"]:
            pairs["terminal_methyl"].append((i,next(j for j,_,_ in nb if elems[j]=="C")))
        if e=="O" and sorted(xs)==["C","C"] and not coord[i]:
            carbons=[j for j,_,_ in nb]
            if all(len(cov[j])>=3 and
                   sum(elems[n]=="O" for n,_,_ in cov[j])==1 for j in carbons):
                pairs["ether"].append((i,*carbons))
                if any(sum(elems[n]=="H" for n,_,_ in cov[j])==3 for j in carbons):
                    pairs["alkoxy"].append((i,*carbons))
        if e=="O" and sorted(xs)==["C","H"] and not coord[i]:
            j = next(j for j,_,_ in nb if elems[j]=="C")
            if j in ring_sites:
                pairs["phenolic_hydroxyl"].append((i,j))
        if e=="N" and sorted(xs)==["C","H","H"] and not coord[i] and i not in ring_sites:
            pairs["primary_amine"].append((i,next(j for j,_,_ in nb if elems[j]=="C")))
        if e in {"F","Cl"} and len(nb)==1 and nb[0][0] in ring_sites:
            pairs["aryl_halide"].append((i,nb[0][0]))
        if e=="N" and xs==["C"] and nb[0][2]<1.23:
            pairs["nitrile"].append((i,nb[0][0]))
    return pairs,coo


def metal_motifs(frac,cell,elems,labels,cov,coord,metals,coo,features):
    azole = {i for r in features["azole_ring"] for i in r}
    structures = {}
    for m,e in enumerate(elems):
        if e not in METALS:
            continue
        neighbors = {(j,s) for j,s,d in coord[m]}
        kind = "unresolved_SBU"
        axial = "unknown"
        path_axis = np.zeros(3)
        details = []
        for other, shift, distance in metals[m]:
            if elems[other]!=e or not 2.2 < distance < 3.05:
                continue
            lifted = {(j, tuple(np.array(s)+shift)) for j,s,d in coord[other]}
            axis = (frac[m] - frac[other] - shift) @ cell / distance
            bridges = []
            seen_a,seen_b = set(),set()
            for i,oxygen in coo.items():
                for a,b in (oxygen,oxygen[::-1]):
                    for j,s in neighbors:
                        if j != a[0]:
                            continue
                        image = np.array(s)-a[1]
                        partner = (b[0],tuple(image+b[1]))
                        if partner in lifted:
                            bridges.append((i,tuple(image),a[0],b[0]))
                            seen_a.add((j,s))
                            seen_b.add(partner)
            if len(bridges)!=4 or len(seen_a)!=4 or len(seen_b)!=4:
                continue
            equatorial = [((frac[j]+s-frac[m]) @ cell)/d for j,s,d in coord[m] if (j,s) in seen_a]
            if max(abs(np.asarray(equatorial)@axis)) > .45:
                continue
            kind = f"{e}2_tetracarboxylate_paddlewheel"
            path_axis = axis
            other_ligands = [(j,s,d) for j,s,d in coord[m] if (j,s) not in seen_a]
            if not other_ligands:
                axial = "outward_axial_donor_absent"
            elif len(other_ligands)==1 and (((frac[other_ligands[0][0]]+other_ligands[0][1]-frac[m]) @ cell)
                    @axis / other_ligands[0][2] > math.cos(math.pi/4)):
                axial = "outward_axial_donor_present"
            details = [dict(partner=labels[other], partner_image=shift, distance_A=distance,
                            bridge_carbon_labels=[labels[c] for c,_,_,_ in bridges],
                            bridge_carbon_images=[list(map(int,s)) for _,s,_,_ in bridges],
                            equatorial_donors=[labels[j] for j,s in sorted(seen_a)])]
            break
        # Alternative resolved local SBU: isolated 4-N center with no shared
        # donor or directly connected metal and azole N donors in distinct rings.
        if kind=="unresolved_SBU" and len(neighbors)==4 and all(elems[j]=="N" and j in azole for j,s in neighbors):
            if not metals[m] and all(len(coord[j])==1 for j,s in neighbors):
                v = np.array([((frac[j]+s-frac[m])@cell)/d for j,s,d in coord[m]])
                angles = np.degrees(np.arccos(np.clip((v@v.T)[np.triu_indices(4,1)],-1,1)))
                if np.all((angles>86)&(angles<138)):
                    kind = f"{e}_mononuclear_tetrahedral_N4_azole_donors"
                elif (angles>155).sum()==2 and np.all((angles[angles<155]>70)&(angles[angles<155]<110)):
                    kind = f"{e}_mononuclear_square_planar_N4_azole_donors"
                details = [dict(donor_angles_deg=angles.tolist())]
                if kind!="unresolved_SBU":
                    axial = "not_assigned"
        structures[m] = (kind, axial, path_axis, details)
    return structures


@njit(cache=True)
def exposed(frac, directions, axial, metal_radius, n, cell, graph, winding, near, xyz, r2):
    counts = np.zeros(4, dtype=np.int64)
    inv = np.linalg.inv(cell)
    axis = np.array([1.,0.,0.])
    axial_defined = np.dot(axial,axial)>.9
    for v in directions:
        cfrac = (frac+(metal_radius*v)@inv)%1.
        c = cfrac@cell
        voxel = cfrac*n
        base = np.floor(voxel).astype(np.int64)
        ix = (base[0]*n[1]+base[1])*n[2]+base[2]
        if not clear(c,axis,near[ix],xyz,r2,0.):
            continue
        in_axial = axial_defined and np.dot(v,axial)>math.cos(35*math.pi/180)
        counts[0] += 1
        counts[2] += in_axial
        for vtx in CORNERS:
            j = base+vtx
            k = ((j[0]%n[0])*n[1]+j[1]%n[1])*n[2]+j[2]%n[2]
            component = graph[k,0]
            if component>=0 and winding[component].any():
                delta = ((j-voxel)/n)@cell
                if translate(c,delta,axis,near[ix],xyz,r2,0.):
                    counts[1] += 1
                    counts[3] += in_axial
                    break
    return counts


def exposure(cell,frac,elems,units,ff_params):
    axes,_ = axes_mesh(2)
    directions = np.r_[axes,-axes]
    fine_axes,_ = axes_mesh(3)
    fine_directions = np.r_[fine_axes,-fine_axes]
    radius = np.array([ff_params[e]/2+1.65 for e in elems])
    shifts = np.asarray(list(itertools.product(range(-1,3), repeat=3)))
    xyz = np.ascontiguousarray((frac[None,:,:]+shifts[:,None,:]).reshape(-1,3) @ cell)
    r2 = np.repeat(np.tile(radius**2,len(shifts))[:,None],2,axis=1)
    tree = cKDTree(xyz)
    output = {i:[] for i in units}
    one_axis = np.array([[1.,0.,0.]])
    for spacing,ds in ((.70,directions),(.50,fine_directions)):
        n = np.ceil(np.linalg.norm(cell,axis=1)/spacing).astype(np.int64)
        ijk = np.indices(tuple(n)).reshape(3,-1).T.copy()
        centers = np.ascontiguousarray((ijk/n)@cell)
        diag = max(np.linalg.norm((v/n)@cell) for v in np.asarray(list(itertools.product((-1,1),repeat=3))))
        near = padded(tree.query_ball_point(centers,float(radius.max()+diag+1e-8)))
        graph,wind,_ = build(ijk,n,centers,cell,one_axis,np.empty((0,2),dtype=np.int64),near,xyz,r2,0.)
        for m,(_,_,axis,_) in units.items():
            cnt = exposed(frac[m],ds,axis,radius[m]+.02,n,cell,graph,wind,near,xyz,r2)
            output[m].append(dict(spacing_A=spacing, directions=len(ds), clear=int(cnt[0]),
                                  connected=int(cnt[1]), clear_axial=int(cnt[2]),
                                  connected_axial=int(cnt[3])))
    return output


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = list(csv.DictReader((SOURCE/"data/structural/population_structural.csv").open()))
    assert len(frozen)==238 and sum(r["top24"]=="True" for r in frozen)==24
    metadata = {r["mof_id"]:r for r in csv.DictReader(META.open())}
    charges = {r["alias"]:r for r in csv.DictReader((SOURCE/"ml/03_CHARGE_FEATURES.csv").open())}
    registry = {}
    for p in list((ROOT/"simulation/raspa/templates").glob("*/full/force_field.json")) + list((ROOT/"simulation/sensitivity/models").glob("*/full/force_field.json")) + list((ROOT/"simulation/sensitivity/eqeq/force_fields").glob("*.json")):
        ff = json.loads(p.read_text())
        lj = {x["name"]:x["parameters"][1] for x in ff["SelfInteractions"] if x["type"].lower()=="lennard-jones"}
        for atom in ff["PseudoAtoms"]:
            if atom["framework"] and atom["name"] in lj:
                e = atom["element"]
                v = lj[atom["name"]]
                assert e not in registry or registry[e]==v
                registry[e] = v
    write = []
    for row in frozen:
        alias, mof_id = row["alias"], row["mof_id"]
        short = OUT/f"{alias}.json"
        if short.exists():
            saved = json.loads(short.read_text())
            for site in saved["metals"]:
                site["SBU"] = site["SBU"].replace("_N4_azolate", "_N4_azole_donors")
            write.append(saved)
            continue
        record = charges[alias]
        cif = ROOT/"structures/original_CIFs"/(mof_id+"_repeat.cif")
        assert record["mof_id"] == mof_id and sha(cif)==record["cif_sha256"]
        cell, frac, labels = read_geometry(cif)
        frac %= 1.
        block = gemmi.cif.read_file(str(cif)).sole_block()
        elems = list(block.find_values("_atom_site_type_symbol"))
        cov,coord,near_metals = bonds(frac,cell,elems,0.)
        baseline = graph_key(cov,coord)
        variants = [bonds(frac,cell,elems,x) for x in (-.06,.06)]
        changed = sorted({labels[i%len(labels)] for v in variants for i,(l,r) in enumerate(
            zip(baseline,graph_key(v[0],v[1]))) if l!=r})
        valence_issue = [labels[i] for i,e in enumerate(elems) if
                         e in {"H","C","N","O","F","Cl"} and not (
                             {"H":(1,1),"C":(2,4),"N":(1,3),"O":(0,2),"F":(1,1),"Cl":(1,1)}[e][0]
                             <=len(cov[i])<={"H":(1,1),"C":(2,4),"N":(1,3),"O":(0,2),"F":(1,1),"Cl":(1,1)}[e][1])]
        nominal_features, coo = linker_motifs(cov,coord,elems)
        components = linker_components(cov,coord,elems,labels)
        linker_atoms = {i for comp in components for i in comp["resolved_indices"]}
        all_features = [nominal_features]+[linker_motifs(a,b,elems)[0] for a,b,c in variants]
        nominal_units = metal_motifs(frac,cell,elems,labels,cov,coord,near_metals,coo,nominal_features)
        variants_units = []
        for a,b,c in variants:
            f,carboxylate = linker_motifs(a,b,elems)
            variants_units.append(metal_motifs(frac,cell,elems,labels,a,b,c,carboxylate,f))
        by_feature = {}
        stable_link = bool(components and not any(comp["periodic_polymeric"] for comp in components)
                           and not any(label in valence_issue for comp in components for label in comp["atom_labels"])
                           and not any(labels[i] in changed for i in linker_atoms))
        for k in FEATURES:
            sets = [{tuple(sorted(f)) for f in t[k] if all(i in linker_atoms for i in f)} for t in all_features]
            invariant = set.intersection(*sets)
            status = "present" if invariant else "absent" if stable_link and not any(sets) else "unknown"
            by_feature[k] = dict(status=status, evidence=[[labels[i] for i in f] for f in sorted(invariant)])
        geometric = exposure(cell,frac,elems,nominal_units,registry)
        sites = []
        for m,(kind,axial,_,evidence) in nominal_units.items():
            if any((v[m][0],v[m][1])!=(kind,axial) for v in variants_units):
                kind, axial = "unresolved_SBU","unknown"
            sites.append(dict(site=labels[m], element=elems[m], SBU=kind, axial=axial,
                              evidence=evidence, periodic_donors=[
                                  dict(site=labels[j], image=s, distance_A=d) for j,s,d in coord[m]],
                              probe=geometric[m]))
        meta = metadata[mof_id]
        assert meta["alias"]==alias
        data = dict(alias=alias, mof_id=mof_id, group="upper24" if row["top24"]=="True" else "remaining214",
                    cif=str(cif.relative_to(ROOT)), cif_sha256=record["cif_sha256"],
                    source_linker_cluster=meta["flig-clusters:cluster_id"] or None,
                    source_metal_cluster=meta["mc-clusters:cluster_id"] or None,
                    source_function_cluster=meta["func-clusters:cluster_id"] or None,
                    source_topology=meta["all_topology_lists:Crystalnet"] or None,
                    bond_sensitivity_labels=changed,valence_review_labels=valence_issue,
                    linker_components=components, features=by_feature, metals=sites)
        short.write_text(json.dumps(data,indent=2))
        write.append(data)
        if len(write)%10==0:
            print(len(write), alias, flush=True)
    (OUT/"framework_evidence.jsonl").write_text("".join(json.dumps(r)+"\n" for r in write))
    aggregate(write)


def aggregate(records):
    framework_rows = []
    for record in records:
        metals = record["metals"]
        fw = {k:record[k] for k in ("alias","mof_id","group","cif_sha256","source_metal_cluster",
                                   "source_linker_cluster","source_function_cluster","source_topology")}
        fw.update({k:v["status"] for k,v in record["features"].items()})
        fw["resolved_SBU_types"] = "|".join(sorted({m["SBU"] for m in metals if m["SBU"]!="unresolved_SBU"}))
        fw["resolved_SBU_sites"] = sum(m["SBU"]!="unresolved_SBU" for m in metals)
        fw["unknown_SBU_sites"] = sum(m["SBU"]=="unresolved_SBU" for m in metals)
        fw["axial_donor_absent_sites"] = sum(m["axial"]=="outward_axial_donor_absent" for m in metals)
        fw["axial_donor_present_sites"] = sum(m["axial"]=="outward_axial_donor_present" for m in metals)
        fw["axial_assignment_unknown_sites"] = len(metals)-fw["axial_donor_absent_sites"]-fw["axial_donor_present_sites"]
        for i,k in enumerate(("coarse","fine")):
            fw[f"metal_probe_connected_sites_{k}"] = sum(m["probe"][i]["connected"]>0 for m in metals)
            fw[f"vacant_axial_probe_connected_sites_{k}"] = sum(
                m["probe"][i]["connected_axial"]>0 and m["axial"]=="outward_axial_donor_absent" for m in metals)
        fw["bond_review_atoms"] = len(record["bond_sensitivity_labels"])
        fw["valence_review_atoms"] = len(record["valence_review_labels"])
        framework_rows.append(fw)
    table(OUT/"framework_assignments.csv",framework_rows)
    groups = []
    for g in ("upper24","remaining214"):
        rows = [r for r in framework_rows if r["group"]==g]
        for k in FEATURES:
            counts = {s:sum(r[k]==s for r in rows) for s in ("present","absent","unknown")}
            groups.append(dict(group=g,metric=k,n=len(rows),**counts,
                               evidence="Stable periodic molecular graph across cutoffs."))
        types = sorted({x for r in framework_rows for x in r["resolved_SBU_types"].split("|") if x})
        for kind in types:
            status = [("present" if kind in r["resolved_SBU_types"].split("|") else
                       "unknown" if r["unknown_SBU_sites"] else "absent") for r in rows]
            groups.append(dict(group=g,metric=kind,n=len(rows),**{s:status.count(s) for s in
                               ("present","absent","unknown")},evidence="Chemically resolved periodic metal motif."))
        for k in ("metal_probe_connected_sites","vacant_axial_probe_connected_sites"):
            for mode in ("coarse","fine"):
                present = sum(r[f"{k}_{mode}"]>0 for r in rows)
                unknown = sum(not r[f"{k}_{mode}"] and r["axial_assignment_unknown_sites"]>0
                              for r in rows) if k.startswith("vacant") else 0
                groups.append(dict(group=g,metric=f"{k}_{mode}",n=len(rows),present=present,
                                   absent=len(rows)-present-unknown,unknown=unknown,
                                   evidence="Geometric sphere test at sampled resolution; no claim of actual adsorption."))
    table(OUT/"group_counts.csv",groups)


if __name__ == "__main__":
    main()
