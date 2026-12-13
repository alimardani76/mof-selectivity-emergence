"""Orientation-resolved CO2 steric graph and saved common-pose integration."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import gemmi
from numba import njit
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.special import logsumexp
from scipy.stats import t

import os
ROOT = Path(os.environ.get("MOF_REPLAY_ROOT", ".")).resolve()
OUT = Path(os.environ.get("MOF_ACCESSIBILITY_OUTPUT", "generated/molecular_accessibility")).resolve()
PINNED = Path(os.environ.get("MOF_REPOSITORY", ".")).resolve()
PHASE4 = Path(os.environ.get("MOF_SWITCHING_ARCHIVE", str(ROOT / "switching"))).resolve() / "traces"
SEEDS = (58101, 58102, 58103)
CATEGORIES = ("proxy_rejected", "isolated_graph", "percolating", "admissible_unattached")
CORNERS = np.asarray(list(itertools.product((0, 1), repeat=3)))


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def axes_mesh(level):
    golden = (1 + math.sqrt(5)) / 2
    raw = [(0, a, b * golden) for a, b in itertools.product((-1, 1), repeat=2)]
    xyz = np.asarray(raw + [p[1:] + p[:1] for p in raw] + [p[2:] + p[:2] for p in raw])
    xyz = [p / np.linalg.norm(p) for p in xyz]
    faces = ConvexHull(xyz).simplices.tolist()
    for _ in range(level):
        middle = {}
        def midpoint(i, j):
            key = tuple(sorted((i, j)))
            if key not in middle:
                v = xyz[i] + xyz[j]
                middle[key] = len(xyz)
                xyz.append(v / np.linalg.norm(v))
            return middle[key]
        finer = []
        for i, j, k in faces:
            a, b, c = midpoint(i, j), midpoint(j, k), midpoint(k, i)
            finer.extend(((i, a, c), (a, j, b), (b, k, c), (a, b, c)))
        faces = finer
    axes = []
    fold = []
    for v in xyz:
        first = next(x for x in v if abs(x) > 1e-12)
        if first > 0:
            axes.append(v)
    axes = np.asarray(axes)
    for v in xyz:
        dots = axes @ v
        i = int(np.argmax(abs(dots)))
        assert abs(abs(dots[i]) - 1) < 1e-12
        fold.append(i)
    edges = sorted({tuple(sorted((fold[i], fold[j]))) for a, b, c in faces
                    for i, j in ((a, b), (b, c), (a, c))})
    return axes, np.array(edges)


@njit(cache=True)
def clear(center, axis, neighbors, xyz, r2, length):
    for j in neighbors:
        if j < 0:
            break
        d = xyz[j] - center
        dd = np.dot(d, d)
        if dd < r2[j, 0]:
            return False
        if dd + length**2 - 2*length*abs(np.dot(d, axis)) < r2[j, 1]:
            return False
    return True


@njit(cache=True)
def translate(c, delta, axis, neighbors, xyz, r2, length):
    norm2 = np.dot(delta, delta)
    if norm2 < 1e-26:
        return clear(c, axis, neighbors, xyz, r2, length)
    for j in neighbors:
        if j < 0:
            break
        for site in (-1, 0, 1):
            d = xyz[j] - c - site*length*axis
            u = min(1.0, max(0.0, np.dot(d, delta) / norm2))
            perp = d - u*delta
            if np.dot(perp, perp) < r2[j, abs(site)]:
                return False
    return True


@njit(cache=True)
def rotate(c, axis, end, neighbors, xyz, r2, length):
    cos_arc = np.dot(axis, end)
    if cos_arc < 0:
        end = -end
        cos_arc = -cos_arc
    orthogonal = end - cos_arc*axis
    sin_arc = math.sqrt(np.dot(orthogonal, orthogonal))
    if sin_arc < 1e-12:
        return clear(c, axis, neighbors, xyz, r2, length)
    v = orthogonal / sin_arc
    for j in neighbors:
        if j < 0:
            break
        d = xyz[j] - c
        dd = np.dot(d, d)
        if dd < r2[j, 0]:
            return False
        a = np.dot(d, axis)
        b = np.dot(d, v)
        maximum = max(abs(a), abs(np.dot(d, end)))
        # A maximum of |a cos(theta) + b sin(theta)| inside the shorter arc.
        if a*b >= 0 and abs(b)*cos_arc <= abs(a)*sin_arc:
            maximum = math.hypot(a, b)
        if dd + length**2 - 2*length*maximum < r2[j, 1]:
            return False
    return True


@njit(cache=True)
def find(i, parent, offset):
    if parent[i] != i:
        j = parent[i]
        parent[i] = find(j, parent, offset)
        offset[i] += offset[j]
    return parent[i]


@njit(cache=True)
def union(a, b, wrap, parent, offset, size, winding):
    a_root = find(a, parent, offset)
    b_root = find(b, parent, offset)
    shift = offset[a] + wrap - offset[b]
    if a_root == b_root:
        for k in range(3):
            winding[a_root, k] |= shift[k] != 0
    else:
        if size[a_root] < size[b_root]:
            a_root, b_root, shift = b_root, a_root, -shift
        parent[b_root] = a_root
        offset[b_root] = shift
        size[a_root] += size[b_root]
        for k in range(3):
            winding[a_root, k] |= winding[b_root, k]


@njit(cache=True)
def spatial_index(p, n):
    return ((p[0] % n[0])*n[1] + p[1] % n[1])*n[2] + p[2] % n[2]


@njit(cache=True)
def build(ijk, n, centers, cell, axes, angular_edges, near, xyz, r2, length):
    na = len(axes)
    nn = len(centers)*na
    parent = np.arange(nn, dtype=np.int32)
    offset = np.zeros((nn, 3), dtype=np.int16)
    size = np.ones(nn, dtype=np.int32)
    winding = np.zeros((nn, 3), dtype=np.bool_)
    admissible = np.zeros((len(centers), na), dtype=np.bool_)
    for i, center in enumerate(centers):
        for k, axis in enumerate(axes):
            admissible[i, k] = clear(center, axis, near[i], xyz, r2, length)
    added = np.zeros(2, dtype=np.int64)
    zero = np.zeros(3, dtype=np.int16)
    for i, center in enumerate(centers):
        if not admissible[i].any():
            continue
        for a, b in angular_edges:
            if admissible[i, a] and admissible[i, b] and rotate(
                    center, axes[a], axes[b], near[i], xyz, r2, length):
                union(i*na+a, i*na+b, zero, parent, offset, size, winding)
                added[0] += 1
        for dim in range(3):
            p = ijk[i].copy()
            p[dim] += 1
            j = spatial_index(p, n)
            wrap = zero.copy()
            wrap[dim] = p[dim] // n[dim]
            for a in range(na):
                if admissible[i, a] and admissible[j, a] and translate(
                        center, cell[dim]/n[dim], axes[a], near[i], xyz, r2, length):
                    union(i*na+a, j*na+a, wrap, parent, offset, size, winding)
                    added[1] += 1
    labels = np.full((len(centers), na), -1, dtype=np.int32)
    for i in range(len(centers)):
        for a in range(na):
            if admissible[i, a]:
                labels[i, a] = find(i*na+a, parent, offset)
    return labels, winding, added


@njit(cache=True)
def classify(fractional, molecular_axes, n, origin, cell, axes, labels, winding, near, xyz, r2, length):
    classes = np.empty(len(fractional), np.uint8)
    axes_t = np.ascontiguousarray(axes.T)
    for i in range(len(fractional)):
        grid = ((fractional[i] - origin) % 1.) * n
        low = np.floor(grid).astype(np.int64)
        axis = molecular_axes[i]
        index = spatial_index(low, n)
        c = (grid/n + origin) @ cell
        if not clear(c, axis, near[index], xyz, r2, length):
            classes[i] = 0
            continue
        # Every corner and all orientation vertices within 25 degrees of the pose.
        # Try both orders of the two exact motions.
        local_axes = np.flatnonzero(np.abs(axis @ axes_t) >= math.cos(math.pi*25/180))
        category = 3
        for corner in CORNERS:
            p = low + corner
            j = spatial_index(p, n)
            d = ((p-grid)/n) @ cell
            if np.max(labels[j]) < 0:
                continue
            can_translate = translate(c, d, axis, near[index], xyz, r2, length)
            for a in local_axes:
                root = labels[j, a]
                if root < 0 or (category == 1 and not winding[root].any()):
                    continue
                valid = can_translate and rotate(c+d, axis, axes[a], near[index], xyz, r2, length)
                if not valid:
                    valid = rotate(c, axis, axes[a], near[index], xyz, r2, length) and translate(
                        c, d, axes[a], near[index], xyz, r2, length)
                if valid:
                    category = 2 if winding[root].any() else 1
                if category == 2:
                    break
            if category == 2:
                break
        classes[i] = category
    return classes


def padded(indices):
    out = np.full((len(indices), max(map(len, indices)) + 1), -1, dtype=np.int32)
    for i, row in enumerate(indices):
        out[i, :len(row)] = row
    return out


def read_geometry(cif):
    block = gemmi.cif.read_file(str(cif)).sole_block()
    uc = gemmi.UnitCell(*[float(block.find_value("_cell_"+k)) for k in
                         ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")])
    xyz = block.find(["_atom_site_fract_"+k for k in "xyz"])
    return np.asarray(uc.orth.mat).T.copy(), np.array([[float(v) for v in row] for row in xyz]), list(
        block.find_values("_atom_site_label"))


def estimate(logw, classes, n, factor):
    w = logw[:n]
    total = logsumexp(w)
    log_b = float(total - np.log(n))
    out = dict(n=n, unmasked_B=np.exp(log_b), unmasked_lnB=log_b,
               unmasked_KH=np.exp(log_b)*factor, ESS=np.exp(2*total-logsumexp(2*w)),
               largest_weight=np.exp(w.max()-total),
               lnB_first_half=logsumexp(w[:n//2])-np.log(n//2),
               lnB_second_half=logsumexp(w[n//2:])-np.log(n//2))
    for i, label in enumerate(CATEGORIES):
        subset = w[classes[:n] == i]
        mass = logsumexp(subset)
        out[f"{label}_poses"] = len(subset)
        out[f"{label}_fraction"] = np.exp(mass-total)
        out[f"{label}_ESS"] = np.exp(2*mass-logsumexp(2*subset)) if len(subset) else 0
    for label, valid in (
        ("winding_only", classes[:n] == 2),
        ("exclude_graph_isolated", classes[:n] != 1),
        ("admissible_only", classes[:n] != 0),
    ):
        delta = logsumexp(w[valid]) - total
        out[f"{label}_KH"] = np.exp(log_b+delta)*factor
        out[f"{label}_delta_ln_KH"] = delta
    return out


def main(alias):
    OUT.mkdir(parents=True,exist_ok=True)
    reference = (PINNED / "simulation/spatial/M029_CO2_full_0.75A_adaptive" if alias == "M029"
                 else PINNED / "simulation/spatial/M085_CO2_full_0.75A_32768orient")
    ff_source = PINNED / f"simulation/raspa/templates/{alias}/full"
    deck = json.loads((ff_source/"simulation_base.json").read_text())["Systems"][0]
    cif = PINNED / "structures/original_CIFs" / (deck["Name"] + ".cif")
    cell, atom_frac, labels = read_geometry(cif)
    phase = PHASE4 / f"{alias}_s{SEEDS[0]}"
    file_records = json.loads((phase/"native_result.json").read_text())["provenance"][0]["files"]
    for path, digest in file_records.items():
        assert sha(ROOT / path) == digest
    ff_file = next(p for p in file_records if "force_field" in Path(p).name)
    ff = json.loads((ROOT / ff_file).read_text())
    guest = json.loads((PINNED/"simulation/raspa/templates/shared/CO2.json").read_text())
    sites = guest["pseudoAtoms"]
    assert sites[0][0] == sites[2][0]
    assert np.array_equal(np.array(sites[0][1]), -np.array(sites[2][1]))
    assert sites[1][1] == [0, 0, 0] and sites[0][1][:2] == [0, 0]
    length = abs(sites[0][1][2])
    sigmas = {row["name"]: row["parameters"][1] for row in ff["SelfInteractions"]
              if row["type"].lower() == "lennard-jones"}
    mixed = (np.array([sigmas[k] for k in labels])[:, None]+[sigmas[sites[1][0]], sigmas[sites[0][0]]])/2
    with np.load(reference/"field.npz") as field:
        origin = field["fractional_coordinates"].reshape(-1, 3)[0] % 1.
        baseline_n = field["shape"].ravel().astype(int)
        assert np.allclose(field["unit_cell_vectors_A"], cell, atol=1e-8, rtol=0)
        archived_lnB = float(logsumexp(field["log_weight"])-np.log(np.prod(baseline_n)))
    inv = np.linalg.inv(cell)
    shifts = np.asarray(list(itertools.product(range(-2, 4), repeat=3)))
    xyz = np.ascontiguousarray(((atom_frac % 1)[None,:,:]+shifts[:,None,:]).reshape(-1,3) @ cell)
    tree = cKDTree(xyz)
    normalizations = json.loads((Path(os.environ["MOF_HENRY_NORMALIZATION"])).read_text())
    prefactor = next(r["factor_mol_kg_Pa_per_B"] for r in normalizations if r["alias"] == alias)
    datasets = []
    for seed in SEEDS:
        phase = PHASE4 / f"{alias}_s{seed}"
        rec = json.loads((phase/"native_result.json").read_text())
        assert rec["status"] == "COMPLETE" and rec["gas_order"][0] == "CO2"
        assert sha(phase/"poses.npy") == rec["pose_sha256"]
        assert sha(phase/"native_reduced.npy") == rec["native_reduced_sha256"]
        pose = np.load(phase/"poses.npy", mmap_mode="r")
        energy = np.load(phase/"native_reduced.npy", mmap_mode="r")[0]
        frac = np.ascontiguousarray((pose[:, :3] @ inv) % 1)
        norm = np.linalg.norm(pose[:, 3:], axis=1)
        assert max(abs(norm-1)) < 1e-12
        axes = np.ascontiguousarray(pose[:, 3:] / norm[:,None])
        logw = -energy.sum(axis=1)
        archived = json.loads((phase/"diagnostics.json").read_text())["corners"]["11"]["gas"]["CO2"]
        assert abs(logsumexp(logw)-np.log(len(logw))-archived["logB"]) < 1e-12
        datasets.append((seed, frac, axes, logw, rec))
    logs = np.array([logsumexp(row[3])-np.log(len(row[3])) for row in datasets])
    within = []
    for _, _, _, logw, _ in datasets:
        w = np.exp(logw-logsumexp(logw)+np.log(len(logw)))
        within.append(w.reshape(-1,10000).mean(axis=1).std(ddof=1)/10)
    se = max(logs.std(ddof=1)/np.sqrt(3), np.linalg.norm(within)/3)
    gate = dict(field=str(reference), field_sha256=sha(reference/"field.npz"),
                archive_lnB=archived_lnB, archive_KH=np.exp(archived_lnB)*prefactor,
                seed_mean_lnB=logs.mean(), lnB_SE=se, difference=logs.mean()-archived_lnB,
                matched_within_pointwise_halfwidth=bool(abs(logs.mean()-archived_lnB)<=t.ppf(.975,2)*se),
                prefactor_mol_kg_Pa_per_B=prefactor,
                cif=str(cif), native_records=[row[-1] for row in datasets])
    (OUT/f"{alias}_normalization.json").write_text(json.dumps(gate, indent=2))
    if not gate["matched_within_pointwise_halfwidth"]:
        print(f"{alias} continuous-pose and archived grid estimates differ; separately calibrate the original grid.", flush=True)
    for spatial, orient in ((1, 2), (2, 3)):
        n = baseline_n*spatial
        axes, edges = axes_mesh(orient)
        ijk = np.indices(tuple(n)).reshape(3,-1).T.copy()
        centers = np.ascontiguousarray((ijk/n+origin) @ cell)
        diagonal = max(np.linalg.norm((sign/n) @ cell) for sign in
                       np.asarray(list(itertools.product((-1, 1), repeat=3))))
        near = padded(tree.query_ball_point(centers, float(mixed.max()+length+diagonal+1e-8)))
        for scale in (1., .95):
            prefix = f"{alias}_grid{spatial}_sigma{scale:.2f}"
            if (OUT/f"{prefix}_weights.csv").exists():
                continue
            radius2 = np.tile((scale*mixed)**2, (len(shifts), 1))
            graph, winding, edge_counts = build(ijk, n, centers, cell, axes, edges, near, xyz, radius2, length)
            components, counts = np.unique(graph[graph >= 0], return_counts=True)
            components_rows = [dict(component=int(k), states=int(v), a=int(winding[k,0]),
                                    b=int(winding[k,1]), c=int(winding[k,2]))
                               for k, v in zip(components, counts)]
            table(OUT/f"{prefix}_components.csv", components_rows)
            graph_stats = dict(shape=n.tolist(), orientations=len(axes),
                               orientation_edge_angle_max_deg=float(np.degrees(np.arccos(
                                   np.abs((axes[edges[:,0]]*axes[edges[:,1]]).sum(axis=1)).clip(0,1))).max()),
                               rotation_edges=int(edge_counts[0]), translation_edges=int(edge_counts[1]),
                               admissible_nodes=int((graph>=0).sum()), winding_components=int(winding[components].any(axis=1).sum()),
                               components=len(components), scale=scale, guest_CO_A=length)
            (OUT/f"{prefix}_graph.json").write_text(json.dumps(graph_stats, indent=2))
            print(prefix, graph_stats, flush=True)
            rows = []
            for seed, frac, pose_axes, logw, _ in datasets:
                classes = classify(frac, pose_axes, n, origin, cell, axes, graph, winding, near, xyz, radius2, length)
                for attempts in (200000, 1000000):
                    rows.append(dict(alias=alias, gas="CO2", state="full", seed=seed, grid_factor=spatial,
                                     sigma_scale=scale, **estimate(logw, classes, attempts, prefactor)))
                print(prefix, seed, rows[-1]["percolating_fraction"], flush=True)
            table(OUT/f"{prefix}_weights.csv", rows)


if __name__ == "__main__":
    main(sys.argv[1])
