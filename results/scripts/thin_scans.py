"""Thin scans into a new directory (originals untouched). usage: python thin_scans.py MODE VALUE OUT_DIR scan.pcd ...
MODE rand: keep a random fraction so the table has VALUE pts/unit^2 (keeps the scan-line pattern)
MODE vox:  voxel-grid downsample with cell VALUE (evens out spacing)"""
import sys, os, numpy as np, open3d as o3d
mode,val,out=sys.argv[1],float(sys.argv[2]),sys.argv[3]; os.makedirs(out,exist_ok=True); rng=np.random.default_rng(0)
def table_density(p):
    t=p[np.abs(p[:,2])<0.4]; c=np.floor(t[:,:2]).astype(int); _,n=np.unique(c,axis=0,return_counts=True); return np.median(n)
dens={}
for f in sys.argv[4:]:
    pc=o3d.io.read_point_cloud(f); p=np.asarray(pc.points); n=os.path.basename(f)
    if mode=='rand':
        # scene density from the matching full scene (crops share it)
        full=f.replace('_transformed_cropped.pcd','_transformed.pcd'); d=dens.get(full) or table_density(np.asarray(o3d.io.read_point_cloud(full).points)); dens[full]=d
        q=p[rng.random(len(p))<min(1,val/d)]
    else: q=np.asarray(pc.voxel_down_sample(val).points)
    o3d.io.write_point_cloud(os.path.join(out,n),o3d.geometry.PointCloud(o3d.utility.Vector3dVector(q)))
    print(f'{n[:44]:44s} {len(p):6d} -> {len(q):6d}')
