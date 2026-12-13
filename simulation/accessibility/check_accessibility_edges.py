"""Verify endpoint-clear collision tests and winding on a periodic synthetic graph."""
import json

import numpy as np

from accessibility import OUT, axes_mesh, build, clear, rotate, translate


def main():
    cx = np.array([0.,0.,0.])
    ax = np.array([1.,0.,0.])
    ay = np.array([0.,1.,0.])
    length = 1.149
    r2 = np.array([[.15**2,.15**2]])
    target_axis = np.array([.5,np.sqrt(3)/2,0.])
    host = np.array([[length*np.sqrt(3)/2,length*.5,0.]])
    near = np.array([0,-1])
    assert clear(cx,ax,near,host,r2,length)
    assert clear(cx,target_axis,near,host,r2,length)
    assert not rotate(cx,ax,target_axis,near,host,r2,length)
    assert not rotate(cx,-ax,target_axis,near,host,r2,length)
    host = np.array([[1.,0.,0.]])
    delta = np.array([2.,0.,0.])
    assert clear(cx,ay,near,host,r2,length)
    assert clear(delta,ay,near,host,r2,length)
    assert not translate(cx,delta,ay,near,host,r2,length)
    n = np.array([3,3,3],dtype=np.int64)
    ijk = np.indices(tuple(n)).reshape(3,-1).T.copy()
    empty_near = np.full((len(ijk),1),-1,dtype=np.int32)
    graph, winding, edges = build(ijk,n,ijk.astype(float),3*np.eye(3),ax[None,:],
                                  np.empty((0,2),dtype=np.int64),empty_near,host,r2,length)
    roots = np.unique(graph)
    assert len(roots)==1 and winding[roots[0]].all() and edges[1]==81
    coarse, _ = axes_mesh(2)
    fine, _ = axes_mesh(3)
    assert len(coarse)==81 and len(fine)==321 and np.allclose(np.max(abs(coarse@fine.T),axis=1),1)
    (OUT/"steric_edge_verification.json").write_text(json.dumps(dict(
        translation_midpoint_overlap_rejected=True, rotation_interior_overlap_rejected=True,
        axis_head_tail_invariance=True, empty_periodic_winding_abc=True,
        orientation_vertices_nested=True),indent=2))


if __name__=="__main__":
    main()
