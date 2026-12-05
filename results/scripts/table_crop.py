"""Automatic crop of a full RealSense scene to the table and what is on it (no manual cropping).
usage: python table_crop.py OUT_DIR scan1.pcd ...   (scans already transformed so the table is roughly z-up)
1) RANSAC planes until one with a near-vertical normal is found (the table, usually the biggest plane)
2) keep the largest DBSCAN cluster of its inliers (the table top), take its xy extent
3) keep scene points inside that extent and from 0.5 below to 15 above the table plane"""
import sys, os, numpy as np, open3d as o3d
out=sys.argv[1]; os.makedirs(out, exist_ok=True)
for f in sys.argv[2:]:
    pc=o3d.io.read_point_cloud(f); p=np.asarray(pc.points); rest=pc; table=None
    o3d.utility.random.seed(0)
    for _ in range(6):
        m,idx=rest.segment_plane(0.3,3,2000); n=np.array(m[:3])/np.linalg.norm(m[:3])
        if abs(n[2])>0.95: table=(m, np.asarray(rest.points)[idx]); break
        rest=rest.select_by_index(idx, invert=True)
    if table is None: print('no table found', f); continue
    m,tp=table; t=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tp))
    lab=np.asarray(t.cluster_dbscan(eps=1.5, min_points=10)); big=np.bincount(lab[lab>=0]).argmax(); tp=tp[lab==big]
    lo,hi=tp[:,:2].min(0),tp[:,:2].max(0)
    n=np.array(m[:3]); s=np.linalg.norm(n); h=(p@n+m[3])/s*np.sign(n[2])     # signed height above table
    keep=np.all((p[:,:2]>=lo)&(p[:,:2]<=hi),1)&(h>-0.5)&(h<15)
    o3d.io.write_point_cloud(os.path.join(out,os.path.basename(f)), pc.select_by_index(np.where(keep)[0]))
    print(f'{os.path.basename(f)[:34]:34s} table z {np.median(tp[:,2]):.2f} xy {np.round(hi-lo,1)} kept {keep.sum()} of {len(p)}')
