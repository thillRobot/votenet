# ground-truth ring for each real pipe scan: circle fit (least squares) to the pipe wall at 1-3 above the table,
# center z = plate top (median height of the plate ring around the pipe), size = pipe diameter
import open3d as o3d, numpy as np, glob, json, sys, os
out={}
for f in sorted(glob.glob(sys.argv[1]+'/*_cropped_scaled40.pcd')):
    pc=o3d.io.read_point_cloud(f); p=np.asarray(pc.points); o3d.utility.random.seed(0)
    m,_=pc.segment_plane(0.3,3,2000); n=np.array(m[:3]); s=np.sign(n[2]); h=(p@n+m[3])*s
    w=p[(h>1.2)&(h<3)]
    A=np.c_[2*w[:,0],2*w[:,1],np.ones(len(w))]; b=(w[:,:2]**2).sum(1); cx,cy,c=np.linalg.lstsq(A,b,rcond=None)[0]; r=np.sqrt(c+cx**2+cy**2)
    d=np.hypot(p[:,0]-cx,p[:,1]-cy); ring=(d>r+0.3)&(d<r+1.5)&(h>0.1)&(h<0.6); top=np.median(h[ring])
    # center point at plate-top height on the fitted plane
    z=(-(m[3])-n[0]*cx-n[1]*cy)/n[2]+top*s/abs(n[2])*np.sign(n[2])
    out[os.path.basename(f)]=[{'center':[float(cx),float(cy),float(z)],'size':[float(2*r),float(2*r),0.7]}]
    print(os.path.basename(f),'r %.2f plate top %.2f wall pts %d resid %.3f'%(r,top,len(w),np.abs(np.hypot(w[:,0]-cx,w[:,1]-cy)-r).mean()))
json.dump(out,open(sys.argv[2],'w'),indent=1)
