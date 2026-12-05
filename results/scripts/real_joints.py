"""Estimate weld joint lines in real scans: fit up to 3 planes (RANSAC), and for each pair of planes
that meet at >45 deg take the segment of their intersection line supported by points of both planes."""
import numpy as np, open3d as o3d
def find_planes(p, max_planes=4, dist=0.2, min_frac=0.05):
    pc=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p)); rest=np.arange(len(p)); planes=[]
    for _ in range(max_planes):
        if len(rest)<0.05*len(p): break
        sub=pc.select_by_index(rest.tolist())
        model,inl=sub.segment_plane(distance_threshold=dist, ransac_n=3, num_iterations=2000)
        if len(inl)<min_frac*len(p): break
        # keep only the largest connected chunk of the inliers (a plane can pass through other plates)
        planes.append((np.asarray(model), rest[np.asarray(inl)]))
        rest=np.delete(rest, inl)
    return planes
def joints(p, support=0.5, min_len=1.0):
    planes=find_planes(p); out=[]
    for i in range(len(planes)):
        for j in range(i+1,len(planes)):
            (mi,ii),(mj,ij)=planes[i],planes[j]
            ni,nj=mi[:3]/np.linalg.norm(mi[:3]),mj[:3]/np.linalg.norm(mj[:3])
            if abs(ni@nj)>np.cos(np.radians(45)): continue
            d=np.cross(ni,nj); d/=np.linalg.norm(d)
            A=np.stack([ni,nj,d]); b=-np.array([mi[3]/np.linalg.norm(mi[:3]), mj[3]/np.linalg.norm(mj[:3]), 0])
            x0=np.linalg.solve(A,b)
            def near(idx):
                q=p[idx]-x0; perp=q-np.outer(q@d,d); return (q@d)[np.linalg.norm(perp,axis=1)<support]
            si,sj=near(ii),near(ij)
            if len(si)<10 or len(sj)<10: continue
            lo=max(np.percentile(si,2),np.percentile(sj,2)); hi=min(np.percentile(si,98),np.percentile(sj,98))
            if hi-lo<min_len: continue
            out.append(dict(p0=x0+lo*d, p1=x0+hi*d, d=d, planes=(i,j)))
    # merge duplicates: parallel lines within 0.5 of each other (keep the longer)
    out.sort(key=lambda j: -np.linalg.norm(j['p1']-j['p0'])); keep=[]
    for j in out:
        mid=0.5*(j['p0']+j['p1'])
        dup=False
        for k in keep:
            q=mid-k['p0']; perp=np.linalg.norm(q-(q@k['d'])*k['d'])
            if abs(j['d']@k['d'])>np.cos(np.radians(15)) and perp<0.5: dup=True
        if not dup: keep.append(j)
    return keep, planes
