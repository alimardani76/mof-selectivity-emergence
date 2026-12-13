"""Retain native RASPA3 snapshots needed for a within-estimator near-half diagnostic."""
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time


MAGIC = 0x6F6B6179
SYSTEM_WEIGHT = 4
HEADER = struct.Struct(">QB13Q")
WIDOM = struct.pack(">QQQ",1,5,5)
WIDOM_PAIRS = struct.Struct(">10d")
FUGACITY_PAIR = struct.Struct(">Qdddd")


def decode_header(blob):
    ver, output, seed, rng_count, budget, steps, initialization, equil, print_every, restart_every, _, _, cycle, stage, systems = HEADER.unpack_from(blob)
    if not (ver==output==systems==1 and budget==50000 and initialization==equil==0
            and restart_every==5000 and stage==3 and 0<=cycle<=budget):
        raise ValueError(f"Unexpected RASPA restart header: {HEADER.unpack_from(blob)}")
    if struct.unpack_from(">Q",blob,len(blob)-8)[0] != MAGIC:
        raise ValueError("RASPA footer marker missing")
    return dict(seed=seed,cycle_index=cycle,rng_count=rng_count,production_cycles=budget,
                system_count=systems,checkpoint_stride=restart_every,steps=steps)


def locate_widom(blob):
    """Find PropertyWidom vectors via their independently duplicated weight sums.

    The tagged pair vectors contain five (Rosenbluth sum, sum of system weights)
    records. The following WidomData records repeat each sum and weight exactly.
    For this empty single system N/V is zero in every record.
    """
    results = []
    start = blob.find(WIDOM)
    while start>=0:
        offset = start+len(WIDOM)
        end = offset+WIDOM_PAIRS.size
        if end+8+5*FUGACITY_PAIR.size < len(blob) and struct.unpack_from(">Q",blob,end)[0]==5:
            p = WIDOM_PAIRS.unpack_from(blob,offset)
            valid = []
            for block in range(5):
                version,total,excess,ideal,weight = FUGACITY_PAIR.unpack_from(blob,end+8+block*FUGACITY_PAIR.size)
                w, n = p[2*block:2*block+2]
                valid.append(version==1 and total==ideal==0 and excess==w and weight==n
                             and math.isfinite(w) and w>=0 and 0<=n<=2000000 and round(n)==n)
            if all(valid) and sum(p[1::2])>0:
                results.append(dict(offset=start,sums=p[::2],counts=p[1::2]))
        start = blob.find(WIDOM,start+1)
    assert len(results)==2, (len(results),[(r["offset"],sum(r["counts"])) for r in results])
    return dict(zip(("CO2","N2"),results))


