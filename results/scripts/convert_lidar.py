"""Convert RPLiDAR (Aubo) scans from github.com/thillRobot/seam_detection to the real-scan frame used here:
crop the table area around the part (metres, z up, table at z~0), scale x40 (metres -> scan units), write *_transformed.pcd.
usage: python convert_lidar.py OUTDIR scan.pcd ..."""
import sys, os, numpy as np, open3d as o3d
out=sys.argv[1]
for f in sys.argv[2:]:
    p=np.asarray(o3d.io.read_point_cloud(f).points)
    if 'table_tee' in f: m=(p[:,2]>-0.05)&(p[:,2]<0.3)                      # already cropped to the table
    else: m=(p[:,0]>-0.65)&(p[:,0]<0.35)&(p[:,1]>-0.95)&(p[:,1]<-0.3)&(p[:,2]>-0.05)&(p[:,2]<0.3)
    q=p[m]*40.0; n=os.path.basename(f).replace('.pcd','')
    o3d.io.write_point_cloud(os.path.join(out,n+'_transformed.pcd'),o3d.geometry.PointCloud(o3d.utility.Vector3dVector(q)))
    print(f'{n:40s} {len(q):7d} pts ext {np.round(np.ptp(q,0),1)}')
