"""Score a checkpoint on the real scans against weld joints estimated from the scans' planes.
A joint counts as found if predicted inside_fillet boxes (conf >= CONF) aligned with it (long axis within 20 deg)
contain (inflated 0.25) at least half its length. A predicted fillet box counts as correct if at least half its
length runs along a joint.
usage: [ONLY='2plateB 3plateA'] python real_score.py CKPT [NPT]   (scores original and 200/unit^2 resampled scans)"""
import os, sys, glob, json, numpy as np, torch, open3d as o3d
R='/home/votenet_ws/votenet'
for d in ['utils','models','custom_features','pointnet2']: sys.path.append(os.path.join(R,d))
from pc_util import random_sampling
from ap_helper import parse_predictions, flip_axis_to_depth
from model_util_custom import CustomDatasetConfig
import votenet
from real_joints import joints
ORIG='/votenet/custom_features/CustomFeatures/sensor_data/realsense_images'; RES='/home/votenet_ws/real_scans_200_realsense'
JF=os.path.join(RES,'joints.json'); CONF=float(os.environ.get('CONF',0.5))
names=sorted(os.path.basename(f) for f in glob.glob(ORIG+'/*_transformed_cropped.pcd') if 'clutter' not in f)
if not os.path.exists(JF):
    np.random.seed(0); o3d.utility.random.seed(0); J={}
    for n in names:
        p=np.asarray(o3d.io.read_point_cloud(os.path.join(ORIG,n)).points); jj,_=joints(p)
        J[n]=[dict(p0=j['p0'].tolist(),p1=j['p1'].tolist()) for j in jj]
    json.dump(J,open(JF,'w'),indent=1)
J=json.load(open(JF))
ckpt=sys.argv[1]; NPT=int(sys.argv[2]) if len(sys.argv)>2 else 40000
cfg=CustomDatasetConfig(); _sd=torch.load(ckpt)['model_state_dict']; cfg.match_checkpoint(_sd)  # 5-class checkpoints too
net=votenet.VoteNet(num_class=cfg.num_class,num_heading_bin=cfg.num_heading_bin,num_size_cluster=cfg.num_size_cluster,
    mean_size_arr=cfg.mean_size_arr,num_proposal=256,input_feature_dim=1,vote_factor=1,sampling='seed_fps').cuda()
net.load_state_dict(_sd); net.eval()
conf=dict(remove_empty_box=True,use_3d_nms=True,nms_iou=0.25,use_old_type_nms=False,cls_nms=True,per_class_proposal=True,conf_thresh=0.05,dataset_config=cfg)
def axis(c):
    E=[c[1]-c[0],c[3]-c[0],c[4]-c[0]]; e=max(E,key=np.linalg.norm); return e/np.linalg.norm(e), np.linalg.norm(e)
def along(box, j):
    # mask of 100 sample points on the joint that lie inside the box (inflated 0.25 for joint-estimate error),
    # or None if the box's long axis is not within 20 deg of the joint direction
    p0,p1=np.array(j['p0']),np.array(j['p1']); L=np.linalg.norm(p1-p0); d=(p1-p0)/L
    a,bl=axis(box)
    if abs(a@d)<np.cos(np.radians(20)): return None
    o=box[0]; A=np.stack([box[1]-box[0],box[3]-box[0],box[4]-box[0]],1); n=np.linalg.norm(A,axis=0)
    P=p0+np.outer(np.linspace(0,1,100),p1-p0)
    t=np.linalg.solve(A,(P-o).T)*n[:,None]
    return np.all((t>=-0.25)&(t<=n[:,None]+0.25),0)
def box_on_joint(box, j):
    # a predicted box is correct if at least half its length runs along the joint
    m=along(box,j)
    if m is None: return False
    L=np.linalg.norm(np.array(j['p1'])-np.array(j['p0'])); return m.mean()*L >= 0.5*min(axis(box)[1],L)
def joint_covered(boxes, j):
    # a joint is found if the fillet boxes along it together cover at least half its length
    cov=np.zeros(100,bool)
    for b in boxes:
        m=along(b,j)
        if m is not None: cov|=m
    return cov.mean()>=0.5
if os.environ.get('ONLY'): names=[n for n in names if n.split('_')[0] in os.environ['ONLY'].split()]  # e.g. ONLY='2plateB 3plateA' (held-out parts)
RUNS=[('original',ORIG,names),('resampled200',RES,names)]
if os.environ.get('FILES'):  # explicit scan list: joints estimated on the fly from each scan
    fl=os.environ['FILES'].split(); RUNS=[('files','',fl)]
    JX=json.load(open(os.environ['JOINTS'])) if os.environ.get('JOINTS') else None   # joints from the cropped scans
    if JX is not None:
        fl=[f for f in fl if os.path.basename(f).replace('_transformed.pcd','_transformed_cropped.pcd') in JX]; RUNS=[('files','',fl)]
    for f in fl:
        if JX is not None: J[f]=JX[os.path.basename(f).replace('_transformed.pcd','_transformed_cropped.pcd')]; continue
        np.random.seed(0); o3d.utility.random.seed(0)
        J[f]=[dict(p0=j['p0'].tolist(),p1=j['p1'].tolist()) for j in joints(np.asarray(o3d.io.read_point_cloud(f).points))[0]]
for label,src,names in RUNS:
    np.random.seed(0); tot=found=npred=good=other=0; per=[]; vt=vf=0
    for n in names:
        p=np.asarray(o3d.io.read_point_cloud(os.path.join(src,n)).points)
        h=p[:,2]-np.percentile(p[:,2],0.99); pc=random_sampling(np.c_[p,h],NPT)[None].astype(np.float32)
        with torch.no_grad(): ep=net({'point_clouds':torch.from_numpy(pc).cuda()})
        ep['point_clouds']=torch.from_numpy(pc).cuda()
        P=[(cfg.class2type[c],flip_axis_to_depth(b),s) for c,b,s in parse_predictions(ep,conf)[0] if s>=CONF]  # corners come back in camera frame
        fil=[b for c,b,s in P if c=='inside_fillet']; other+=len(P)-len(fil)
        hit=[joint_covered(fil,j) for j in J[n]]
        ok=[any(box_on_joint(b,j) for j in J[n]) for b in fil]
        isv=[abs(np.array(j['p1'])[2]-np.array(j['p0'])[2])>0.8*np.linalg.norm(np.array(j['p1'])-np.array(j['p0'])) for j in J[n]]
        vt+=sum(isv); vf+=sum(h for h,v in zip(hit,isv) if v)
        tot+=len(hit); found+=sum(hit); npred+=len(fil); good+=sum(ok)
        per.append(f"{os.path.basename(n).replace('_transformed_cropped.pcd','')}:{sum(hit)}/{len(hit)}")
    print(f'[{label}] joints found {found}/{tot} ({found/max(tot,1):.2f}) | fillet boxes on a joint {good}/{npred} ({good/max(npred,1):.2f}) | other-class boxes {other} | vertical joints {vf}/{vt}, horizontal {found-vf}/{tot-vt} | conf>={CONF}')
    print('   ', ' '.join(per))
