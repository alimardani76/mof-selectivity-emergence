"""Replay baseline and score the same poses with independently gated host charges."""
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.special import logsumexp

ROOT = Path(os.environ["MOF_REPLAY_ROOT"]).resolve()
OUT = Path(os.environ.get("MOF_CHARGE_OUTPUT", str(ROOT / "charge_sensitivity"))).resolve()
P4 = Path(os.environ["MOF_SWITCHING_ARCHIVE"]).resolve()
PANEL = ("M029", "M084", "M085", "M089", "M171")
SEEDS = (58101, 58102, 58103)
N = 1000000
BLOCK = 10000
sys.path.insert(0, str(P4))
from backend import load
from trace_worker import atomic


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def trace(alias, seed):
    p = P4/"traces"/f"{alias}_s{seed}"
    rec = read(p/"native_result.json")
    prepared = read(p/"prepared.json")
    assert rec["status"] == "COMPLETE" and rec["native_backend_version"] == "3.0.29"
    assert rec["columns"] == ["U_LJ_over_kBT", "U_Coulomb_over_kBT"] and rec["gas_order"] == ["CO2", "N2"]
    for key, name, record in (("pose_sha256", "poses.npy", rec),
                              ("native_reduced_sha256", "native_reduced.npy", rec),
                              ("wca_reduced_sha256", "wca_reduced.npy", prepared)):
        assert sha(p/name) == record[key]
    return p, rec, [np.load(p/x, mmap_mode="r") for x in ("poses.npy","native_reduced.npy","wca_reduced.npy")]


def factory(alias, gas, mode, ff_path=None):
    ns = load()
    if ff_path is not None:
        resolver = ns["RESOLVER"]
        class Route:
            def project(self, path):
                if path.endswith(f"templates/{alias}/{mode}/force_field.json"):
                    return ff_path
                return resolver.project(path)
        ns["RESOLVER"] = Route()
    result = ns["FixedPositionEnergy"](alias, gas, mode)
    return ns, result


def gate():
    assert all(r["passed"] == "True" for name in ("periodic_gate.csv", "reference_gate.csv")
               for r in csv.DictReader((OUT/name).open()))
    charges = {alias: {} for alias in PANEL}
    for row in csv.DictReader((OUT/"alt_charges.csv").open()):
        by_site = charges[row["alias"]]
        assert row["atom_label"] not in by_site
        by_site[row["atom_label"]] = row
    gate_rows = []
    for alias in PANEL:
        by_site = charges[alias]
        first_record = read(P4/"traces"/f"{alias}_s{SEEDS[0]}"/"native_result.json")
        ff_path = next(ROOT/p for p in first_record["provenance"][0]["files"] if "force_field" in Path(p).name)
        old = read(ff_path)
        records = [atom for atom in old["PseudoAtoms"] if atom["framework"]]
        assert {atom["name"] for atom in records} == set(by_site)
        for atom in records:
            row = by_site[atom["name"]]
            assert row["element"] == atom["element"] and abs(float(row["original_charge_e"])-atom["charge"])<1e-12
            atom["charge"] = float(row["charge_e"])
        assert abs(sum(atom["charge"] for atom in records)) < 1e-10
        ff = (OUT/f"{alias}_EQeq_force_field.json").resolve()
        atomic(ff, old)
        for gi, gas in enumerate(("CO2","N2")):
            ns, original = factory(alias, gas, "full")
            _, alt = factory(alias, gas, "full", ff)
            assert alt.replication.tolist()==original.replication.tolist() and alt.temperature==original.temperature==298
            assert alt.cutoff_vdw==original.cutoff_vdw and alt.cutoff_coulomb==original.cutoff_coulomb
            beta = 1/(ns["KB"]*original.temperature)
            for seed in SEEDS:
                p, rec, (poses, scores, wca) = trace(alias, seed)
                archived_diag = read(p/"diagnostics.json")["corners"]
                for src, h in rec["provenance"][gi]["files"].items():
                    assert sha(ROOT/src)==h
                choice = np.random.default_rng(seed).choice(N, 96, replace=False)
                importance = np.argpartition(scores[gi].sum(axis=1), 32)[:32]
                selected = np.unique(np.r_[choice, importance])
                actual_lj = []
                raw_coul = []
                image_residual = []
                for i in selected:
                    c, a = poses[i,:3], poses[i,3:]
                    base_energy = original.energy(c,a)
                    alt_energy = alt.energy(c,a)
                    actual_lj.append((base_energy["vdw_internal"]*beta,alt_energy["vdw_internal"]*beta))
                    raw_coul.append(base_energy["electrostatic_internal"]*beta)
                    if len(image_residual)<12:
                        changed = alt.energy(c+alt.cell[1],-a)
                        image_residual.append(abs(changed["electrostatic_internal"]-alt_energy["electrostatic_internal"])*beta)
                lj_err = np.abs(np.asarray(actual_lj)-scores[gi,selected,0,None])
                lj_max_scaled = np.max(lj_err/np.maximum(1,abs(scores[gi,selected,0,None])))
                c_err = float(np.max(abs(np.asarray(raw_coul)-scores[gi,selected,1])))
                logb_error = []
                coul = scores[gi,:,1]
                lj = scores[gi,:,0]
                for state, logw in (("00",-wca[gi]),("10",-lj),("01",-wca[gi]-coul),("11",-lj-coul)):
                    replay_logb = logsumexp(logw)-np.log(N)
                    logb_error.append(abs(replay_logb-archived_diag[state]["gas"][gas]["logB"]))
                row = dict(alias=alias, gas=gas, seed=seed, baseline_probe_poses=len(selected),
                           baseline_coulomb_max_abs_reduced=c_err, baseline_LJ_and_alt_LJ_max_relative=lj_max_scaled,
                           alternative_supercell_image_and_head_tail_max_abs_reduced=max(image_residual),
                           archived_all_pose_corner_logB_max_abs=max(logb_error),
                           alternative_force_field_sha256=sha(ff), source_trace=rec["native_reduced_sha256"])
                row["pass"] = (c_err < 1e-8 and lj_max_scaled < 1e-9 and max(image_residual)<1e-8
                               and max(logb_error)<3e-5)
                gate_rows.append(row)
    with (OUT/"baseline_and_native_gate.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(gate_rows[0]))
        writer.writeheader()
        writer.writerows(gate_rows)
    assert all(row["pass"] for row in gate_rows)
    print("All five frameworks passed baseline and native fixed-pose gates.", flush=True)


def worker(alias, seed):
    base, rec, (poses, _, _) = trace(alias, seed)
    ff_file = OUT/f"{alias}_EQeq_force_field.json"
    local = ROOT/"charge_traces"/f"{alias}_s{seed}"
    local.mkdir(parents=True, exist_ok=True)
    target = local/"alt_coul_reduced.npy"
    cp = local/"checkpoint.json"
    key = dict(pose_sha256=rec["pose_sha256"], force_field_sha256=sha(ff_file),
               source_sha256=sha(Path(__file__)))
    if cp.exists():
        state = read(cp)
        assert state["key"] == key
        output = np.lib.format.open_memmap(target, mode="r+")
    else:
        output = np.lib.format.open_memmap(target, mode="w+", dtype="float64", shape=(2,N))
        state = dict(key=key, next=[0,0])
        atomic(cp,state)
    for gi, gas in enumerate(("CO2", "N2")):
        if state["next"][gi] == N:
            continue
        ns, model = factory(alias, gas, "full", ff_file)
        beta = 1/(ns["KB"]*model.temperature)
        relative = model.relative[:,2]
        for start in range(state["next"][gi], N, BLOCK):
            part = poses[start:start+BLOCK]
            positions = part[:,:3,None] + part[:,3:,None]*relative[None,None,:]
            positions = positions.transpose(0,2,1).tolist()
            for i, placement in enumerate(positions, start):
                for atom, position in zip(model.guest_atoms, placement):
                    atom.position = position
                energy = model.system.compute_total_energies().coulomb_energy()
                output[gi,i] = (energy-model.baseline[2])*beta
            assert np.isfinite(output[gi,start:start+BLOCK]).all()
            output.flush()
            state["next"][gi] = start+BLOCK
            atomic(cp,state)
    del output
    atomic(OUT/f"{alias}_s{seed}_trace.json", dict(alias=alias, seed=seed, n=N, **key,
           RASPALIB="3.0.29", native_adapter_sha256=rec["backend_source_sha256"],
           base_trace=str(base.relative_to(ROOT)), local_trace=str(target.relative_to(ROOT)),
           sha256=sha(target), column="U_Coulomb / kBT", gas_order=["CO2","N2"]))
    print(alias, seed, "complete", flush=True)


def launch():
    sys.path.insert(0, str(P4))
    from run import NATIVE, native_env
    env = native_env()
    env["TEMP"] = env["TMP"] = str(OUT)
    cmd = [str(NATIVE), str(Path(__file__).resolve())]
    logfile = OUT/"run.log"
    def run(args):
        path = logfile if args[0]=="gate" else OUT/f"{args[1]}_s{args[2]}.log"
        with path.open("a", encoding="utf-8") as file:
            file.write(str(cmd+args)+"\n")
            file.flush()
            subprocess.run(cmd+args, cwd=ROOT, env=env, stdout=file, stderr=file, check=True)
    run(["gate"])
    jobs = [["worker", a, str(s)] for a in PANEL for s in SEEDS
            if not (OUT/f"{a}_s{s}_trace.json").is_file()]
    # Three native Widom jobs are running concurrently on this six-core host.
    # Reuse completed checkpoints. Each summary is written only after both gases.
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run, job):job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except subprocess.CalledProcessError:
                errors.append(futures[future])
    assert not errors, errors


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "gate":
        gate()
    elif action == "launch":
        launch()
    else:
        assert action == "worker"
        worker(sys.argv[2], int(sys.argv[3]))
