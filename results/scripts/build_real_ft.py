"""Labelled real scans for fine-tuning, in the training-data format (scene*_vert/_ins_label/_sem_label/_bbox.npy).
plate scans: hand crops from sensor_data/realsense_images with the plane-fit joints (joints.json) -> inside_fillet boxes
pipe scans: 1plate_1tube crops, the object cut out the way scene_infer.py does it (GROW=1 PLANAR=0.8 MIN_XY=5),
            ring from a circle fit to the pipe wall -> circular_fillet box
Split by PART (all views of a part on one side): train 2plateC, 2plateD, pipe A; test 2plateB, 3plateA, pipe B.
Only the joints/rings are labelled: corners and edges on the real scans count as background."""
import os, sys, json, glob, numpy as np, open3d as o3d
OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True)
TRAIN_PARTS=['2plateC','2plateD','1plate_1tube_partA']
FW=1.0      # fillet box cross-section (real joints are ~2x the synthetic ones; synthetic 3plateA boxes are ~0.75)
LEG=0.6     # assumed ring weld leg + label margin outside the pipe wall
J=json.load(open('/home/votenet_ws/real_scans_200_realsense/joints.json'))
info=[]
def save(name,p,ins,sem,boxes):
    np.save(f'{OUT}/{name}_vert.npy',p.astype(np.float32)); np.save(f'{OUT}/{name}_ins_label.npy',ins.astype(np.uint32))
    np.save(f'{OUT}/{name}_sem_label.npy',sem.astype(np.uint32)); np.save(f'{OUT}/{name}_bbox.npy',np.array(boxes))
# plates
for k,f in enumerate(sorted(glob.glob('/votenet/custom_features/CustomFeatures/sensor_data/realsense_images/*_transformed_cropped.pcd'))):
    key=os.path.basename(f); part=key.split('_')[0]
    p=np.asarray(o3d.io.read_point_cloud(f).points); ins=np.zeros(len(p)); sem=np.zeros(len(p)); boxes=[]
    for i,j in enumerate(J[key]):
        a,b=np.array(j['p0']),np.array(j['p1']); d=b-a; L=np.linalg.norm(d); u=d/L
        t=(p-a)@u; perp=np.linalg.norm(p-a-np.outer(t,u),axis=1); m=(t>0)&(t<L)&(perp<FW/2*1.2)
        ins[m]=i+1; sem[m]=4
        if abs(u[2])>0.8: ang=[0,np.pi/2,np.pi]                      # vertical joint (synthetic: 0, +-pi/2, pi)
        else: ang=[0,0,np.mod(np.arctan2(u[1],u[0]),np.pi)]           # horizontal: heading = joint azimuth mod pi
        boxes.append([*(a+b)/2,L,FW,FW,*ang,4])
    name=f'scene9{k:05d}_real{part}_'+key.split('_')[1]
    save(name,p,ins,sem,boxes); info.append((name,part,len(p),len(boxes),int((sem>0).sum())))
# pipes
src=open('/home/votenet_ws/votenet/results/scripts/scene_infer.py').read()
os.environ.update(GROW='1',PLANAR='0.8',MIN_XY='5'); g={'__name__':'x'}
pre='import os, numpy as np, open3d as o3d\n'+src[src.index('CONF=float'):src.index('ckpt,outpng,files')]  # only the settings, no network
body=src[src.index('def objects'):src.index('def predict')]
exec(pre+body,g)
for k,f in enumerate(sorted(glob.glob('/votenet/custom_features/CustomFeatures/demo_files/single_scans/1plate_1tube/*_cropped_scaled40.pcd'))):
    base=os.path.basename(f); part='_'.join(base.split('_')[:3])
    full=np.asarray(o3d.io.read_point_cloud(f).points); o3d.utility.random.seed(0)
    objs=g['objects'](full); assert len(objs)==1,(f,len(objs)); p=objs[0]
    pc=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(full)); m,_=pc.segment_plane(0.3,3,2000); n=np.array(m[:3]); s=np.sign(n[2])
    hs=lambda x:(x@n+m[3])*s
    hf=hs(full); w=full[(hf>1.2)&(hf<3)]; h=hs(p)
    A=np.c_[2*w[:,0],2*w[:,1],np.ones(len(w))]; cx,cy,c=np.linalg.lstsq(A,(w[:,:2]**2).sum(1),rcond=None)[0]; R=np.sqrt(c+cx**2+cy**2)
    r=np.hypot(p[:,0]-cx,p[:,1]-cy); top=np.median(h[(r>R+0.3)&(r<R+1.5)&(h>0.1)&(h<0.6)])
    lab=(r>R-0.3)&(r<R+LEG)&(h>top-0.15)&(h<top+LEG)
    zc=np.median(p[lab,2])  # box center height in scan coordinates
    ins=lab.astype(float); sem=lab*6.0
    box=[cx,cy,zc,2*(R+LEG),2*(R+LEG),LEG+0.15,0,0,0,6]
    name=f'scene95{k:04d}_real{part.replace("1plate_1tube_","pipe")}_'+base.split('_')[3]
    save(name,p,ins,sem,[box]); info.append((name,part,len(p),1,int(lab.sum())))
    print(base,'R %.2f top %.2f box'%(R,top),np.round(box[:6],2))
tr=[i[0] for i in info if i[1] in TRAIN_PARTS]; te=[i[0] for i in info if i[1] not in TRAIN_PARTS]
open(f'{OUT}/../real_train.txt','w').write('\n'.join(tr)+'\n'); open(f'{OUT}/../real_test.txt','w').write('\n'.join(te)+'\n')
for i in info: print(*i, 'TRAIN' if i[1] in TRAIN_PARTS else 'TEST')
