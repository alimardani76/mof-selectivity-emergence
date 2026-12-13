"""Published Wilmer EQeq model, using converged periodic lattice sums and KKT solve."""
from pathlib import Path
import csv
import itertools
import json
import math

import gemmi
import numpy as np
from numba import njit
from scipy.linalg import null_space

import argparse
import hashlib

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_geometry(cif):
    block = gemmi.cif.read_file(str(cif)).sole_block()
    uc = gemmi.UnitCell(*[float(block.find_value("_cell_"+k)) for k in
                         ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")])
    xyz = block.find(["_atom_site_fract_"+k for k in "xyz"])
    return np.asarray(uc.orth.mat).T.copy(), np.array([[float(v) for v in row] for row in xyz]), list(
        block.find_values("_atom_site_label"))




ROOT = Path(__file__).resolve().parents[3]
OUT = None
UPSTREAM = None
PANEL = ("M029", "M084", "M085", "M089", "M171")
METHOD = {
    "model": "Wilmer et al. extended charge equilibration (periodic EQeq)",
    "paper": "https://doi.org/10.1021/jz3008485",
    "implementation_reference": "https://github.com/danieleongari/EQeq/tree/6490320942fde98ad92a2d5f679887e3480051f5",
    "selection_basis": "MOF-specific published periodic method with REPEAT benchmarks, independent of the ARC-MOF REPEAT fitting and covering Co/Ni; no selectivity used for selection",
    "parameters": {"lambda": 1.2, "k_eV_A": 14.4, "H_EA_eV": -2., "H_IP_eV": 13.598,
                   "charge_centers": "upstream table, Co and Ni centered at +2"},
    "limits": {"charge_sum_e": 1e-10, "equivalent_representation_e": 1e-8,
               "converged_sums_and_ewald_split_e": 1e-8, "KKT_eV": 1e-9,
               "reference_rounded_e": 1e-12},
}


@njit(cache=True)
def real_matrix(frac, cell, hardness, shifts, eta, centered):
    n = len(frac)
    m = np.empty((n, n))
    for i in range(n):
        for j in range(i+1):
            alpha = math.sqrt(hardness[i]*hardness[j])/14.4
            d = frac[i] - frac[j]
            if centered:
                d -= np.rint(d)
            dx = d[0]*cell[0,0] + d[1]*cell[1,0] + d[2]*cell[2,0]
            dy = d[0]*cell[0,1] + d[1]*cell[1,1] + d[2]*cell[2,1]
            dz = d[0]*cell[0,2] + d[1]*cell[1,2] + d[2]*cell[2,2]
            total = 0.
            for x, y, z in shifts:
                r2 = (dx+x)**2+(dy+y)**2+(dz+z)**2
                if r2 < 1e-20:
                    if i != j:
                        raise ValueError("Distinct atoms coincide")
                    continue
                r = math.sqrt(r2)
                total += math.erfc(r/eta)/r+math.exp(-alpha**2*r2)*(2*alpha-alpha**2*r-1/r)
            m[i, j] = m[j, i] = total
    return m


def image_indices(n):
    return np.array(list(itertools.product(range(-n,n+1), repeat=3)))


def solve(frac, cell, chi, hardness, n_real, n_fourier, eta, centered=True):
    real = real_matrix(frac, cell, hardness, image_indices(n_real) @ cell, eta, centered)
    g = image_indices(n_fourier)
    g = g[np.any(g!=0, axis=1)]
    k = (2*np.pi*g) @ np.linalg.inv(cell).T
    k2 = (k*k).sum(axis=1)
    coeff = (4*np.pi/abs(np.linalg.det(cell))) * np.exp(-.25*eta**2*k2)/k2
    phase = (2*np.pi*frac) @ g.T
    cos = np.cos(phase)*np.sqrt(coeff)
    sin = np.sin(phase)*np.sqrt(coeff)
    matrix = 1.2 * (14.4/2) * (real + cos@cos.T + sin@sin.T)
    matrix[np.diag_indices_from(matrix)] += hardness-1.2*14.4/(eta*np.sqrt(np.pi))
    n = len(frac)
    kkt = np.ones((n+1,n+1))
    kkt[:-1,:-1] = matrix
    kkt[-1,-1] = 0
    rhs = np.r_[-chi, 0]
    answer = np.linalg.solve(kkt, rhs)
    return answer[:-1], float(np.max(np.abs(kkt@answer-rhs))), matrix


def element_parameters():
    data = UPSTREAM / "data"
    centers = {line.split()[0]:int(line.split()[1])
               for line in (data/"chargecenters.dat").read_text().splitlines() if line.strip()}
    params = {}
    for line in (data/"ionizationdata.dat").read_text().splitlines():
        if not line.strip() or not line.split()[0].isdigit():
            continue
        _, element, _, *energies = line.split()
        if element not in ("H","C","N","O","F","Cl","S","P","Cu","Zn","Co","Ni"):
            continue
        c = centers[element]
        lo, hi = map(float, energies[c:c+2])
        if element == "H":
            lo, hi = -2., 13.598
        hardness = hi-lo
        params[element] = (.5*(hi+lo)-c*hardness, hardness)
    return params


def structure(path, params):
    cell, frac, labels = read_geometry(path)
    block = gemmi.cif.read_file(str(path)).sole_block()
    elems = list(block.find_values("_atom_site_type_symbol"))
    chi, hardness = np.array([params[e] for e in elems]).T
    return cell, frac, labels, elems, chi, hardness


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    global ROOT, OUT, UPSTREAM
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    p.add_argument("--reference-dir", type=Path, required=True, help="Pinned upstream EQeq checkout")
    p.add_argument("--out", type=Path, default=Path("generated/eqeq"))
    args = p.parse_args(); ROOT=args.repo.resolve(); UPSTREAM=args.reference_dir.resolve(); OUT=args.out.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    input_hashes = {str(p.relative_to(UPSTREAM)):sha(p) for p in (UPSTREAM/"data").glob("*.dat")}
    (OUT/"scheme.json").write_text(json.dumps({**METHOD, "source_data_sha256": input_hashes}, indent=2))
    params = element_parameters()
    refs = []
    for name in ("IRMOF1", "HKUST1"):
        folder = UPSTREAM/"examples"/name
        cif = folder/(name+".cif")
        archived = next((folder/"output").glob("*.json"))
        cell, frac, _, _, chi, hard = structure(cif, params)
        q, residual, _ = solve(frac, cell, chi, hard, 2, 2, 50, centered=False)
        ref = np.asarray(json.loads(archived.read_text()))
        # Mirror the legacy export solely to compare against its reference files.
        # Production charges retain the full-precision constrained solution.
        decimals = np.rint(q*1000).astype(np.int64)
        imbalance = decimals.sum()
        decimals[:abs(imbalance)] -= np.sign(imbalance)
        error = float(abs(decimals/1000-ref).max())
        refs.append(dict(sample=name, atoms=len(q), max_abs_difference_e=error,
                         raw_difference_vs_3decimal_archive_e=float(abs(q-ref).max()),
                         legacy_rounding_adjustments=int(abs(imbalance)),
                         input_sha256=sha(cif), reference_sha256=sha(archived), kkt_residual_eV=residual,
                         passed=bool(error<=METHOD["limits"]["reference_rounded_e"])))
        print(refs[-1], flush=True)
    write_rows(OUT/"reference_gate.csv", refs)
    inventory = {r["alias"]:r["mof_id"] for r in csv.DictReader(
        (ROOT/"data/framework_aliases.csv").open(encoding="utf-8-sig"))}
    checks, charges = [], []
    for alias in PANEL:
        cif = ROOT/"structures/original_CIFs"/(inventory[alias]+"_repeat.cif")
        cell, frac, labels, elems, chi, hard = structure(cif, params)
        base = np.array(list(map(float, gemmi.cif.read_file(str(cif)).sole_block().find_values(
            "_atom_type_partial_charge"))))
        widths = 1/np.linalg.norm(np.linalg.inv(cell),axis=0)
        eta = math.sqrt(widths.min()*widths.max())/math.sqrt(np.pi)
        q, residual, matrix = solve(frac, cell, chi, hard, 4, 8, eta)
        q_hi, _, _ = solve(frac, cell, chi, hard, 6, 12, eta)
        q_split, _, _ = solve(frac, cell, chi, hard, 7, 15, eta*0.8)
        image = frac.copy()
        image[0] += [3,-4,2]
        q_image, _, _ = solve(image, cell, chi, hard, 4, 8, eta)
        wrapped = (frac + [.53,.27,.11]) % 1.
        q_wrapped, _, _ = solve(wrapped, cell, chi, hard, 4, 8, eta)
        rev = np.arange(len(frac))[::-1]
        q_rev, _, _ = solve(frac[rev], cell, chi[rev], hard[rev], 4, 8, eta)
        z = null_space(np.ones((1,len(q))))
        min_eigen = float(np.linalg.eigvalsh(z.T@matrix@z)[0])
        checks.append(dict(alias=alias, atom_count=len(q), mapping_unique=len(labels)==len(set(labels)),
                           cif_sha256=sha(cif), original_sum_e=base.sum(), eqeq_sum_e=q.sum(),
                           charge_min_e=q.min(), charge_max_e=q.max(), projected_min_eigen_eV=min_eigen,
                           kkt_residual_eV=residual, eta_A=eta,
                           more_terms_max_e=abs(q_hi-q).max(), ewald_split_max_e=abs(q_split-q).max(),
                           atom_image_max_e=abs(q_image-q).max(), wrapped_origin_max_e=abs(q_wrapped-q).max(),
                           reversed_site_order_max_e=abs(q_rev[::-1]-q).max()))
        lim = METHOD["limits"]
        row = checks[-1]
        row["passed"] = (row["mapping_unique"] and abs(row["eqeq_sum_e"]) <= lim["charge_sum_e"]
                          and min_eigen>0 and residual<=lim["KKT_eV"]
                          and max(row[k] for k in ("atom_image_max_e","wrapped_origin_max_e","reversed_site_order_max_e"))
                          <= lim["equivalent_representation_e"]
                          and max(row["more_terms_max_e"],row["ewald_split_max_e"]) <= lim["converged_sums_and_ewald_split_e"])
        print(row, flush=True)
        for label, e, old, updated in zip(labels, elems, base, q):
            charges.append(dict(alias=alias, atom_label=label, element=e, original_charge_e=old, charge_e=updated))
    write_rows(OUT/"periodic_gate.csv", checks)
    if not all(r["passed"] for r in refs+checks):
        raise RuntimeError("Periodic EQeq failed a registered gate. See the saved gate CSVs.")
    write_rows(OUT/"alt_charges.csv", charges)


if __name__ == "__main__":
    main()
