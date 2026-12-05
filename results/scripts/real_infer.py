import os, sys, glob, numpy as np, torch
R='/home/votenet_ws/votenet'
for d in ['utils','models','custom_features','pointnet2']: sys.path.append(os.path.join(R,d))
import open3d as o3d, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pc_util import random_sampling
from ap_helper import parse_predictions, flip_axis_to_depth
from model_util_custom import CustomDatasetConfig
import votenet
ckpt, outpng = sys.argv[1], sys.argv[2]; CONF=float(os.environ.get('CONF',0.3)); NPT=int(sys.argv[3]) if len(sys.argv)>3 else 40000
cfg=CustomDatasetConfig(); _sd=torch.load(ckpt)['model_state_dict']; cfg.match_checkpoint(_sd)  # 5-class checkpoints too
net=votenet.VoteNet(num_class=cfg.num_class,num_heading_bin=cfg.num_heading_bin,num_size_cluster=cfg.num_size_cluster,
    mean_size_arr=cfg.mean_size_arr,num_proposal=256,input_feature_dim=1,vote_factor=1,sampling='seed_fps').cuda()
net.load_state_dict(_sd); net.eval()
conf=dict(remove_empty_box=True,use_3d_nms=True,nms_iou=0.25,use_old_type_nms=False,cls_nms=True,per_class_proposal=True,conf_thresh=CONF,dataset_config=cfg)
SRC=os.environ.get('SCANS','/votenet/custom_features/CustomFeatures/sensor_data/realsense_images'); import json; JNT=json.load(open('/home/votenet_ws/real_scans_200_realsense/joints.json')); names=[os.path.basename(x) for x in glob.glob('/votenet/custom_features/CustomFeatures/sensor_data/realsense_images/*_transformed_cropped.pcd') if 'clutter' not in x]; files=sorted(os.path.join(SRC,n) for n in names)
if os.environ.get('FILES'): files=os.environ['FILES'].split()  # explicit scan list
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from real_joints import joints as find_joints
NC=5 if len(files)>6 else len(files); NR=-(-len(files)//NC)
col={'inside_fillet':'purple','outside_fillet':'magenta','inside_corner':'blue','outside_corner':'teal','inside_outside_corner':'gray','circular_fillet':'orange'}
fig=plt.figure(figsize=(4.8*NC,4.4*NR+0.8)); np.random.seed(0)
for k,f in enumerate(files):
    p=np.asarray(o3d.io.read_point_cloud(f).points)
    h=p[:,2]-np.percentile(p[:,2],0.99); pc=random_sampling(np.c_[p,h],NPT)[None].astype(np.float32)
    with torch.no_grad(): ep=net({'point_clouds':torch.from_numpy(pc).cuda()})
    ep['point_clouds']=torch.from_numpy(pc).cuda()
    P=parse_predictions(ep,conf)[0]
    good=[(cfg.class2type[c],flip_axis_to_depth(b),s) for c,b,s in P if s>=CONF]  # corners come back in camera frame
    ax=fig.add_subplot(NR,NC,k+1,projection='3d',computed_zorder=False); ax.scatter(*p.T,s=0.3,c='0.55',alpha=0.5,zorder=1)
    cnt={}
    for c,b,s in good:
        cnt[c]=cnt.get(c,0)+1
        for i,j in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
            ax.plot(*np.c_[b[i],b[j]],c=col[c],lw=2,zorder=10)
    J=JNT.get(os.path.basename(f)) if f.startswith(SRC) else None
    if os.environ.get('JOINTS'): J=json.load(open(os.environ['JOINTS'])).get(os.path.basename(f).replace('_transformed.pcd','_transformed_cropped.pcd'),[])
    if J is None: J=[dict(p0=a.tolist(),p1=b.tolist()) for a,b in [(j['p0'],j['p1']) if isinstance(j,dict) else j[:2] for j in find_joints(p)[0]]]
    for j in J: ax.plot(*np.c_[j['p0'],j['p1']],c='red',lw=1.2,ls='--',zorder=11)
    ax.view_init(*[float(v) for v in os.environ.get('VIEW','35,-60').split(',')]); ax.set_box_aspect(np.ptp(p,0)); ax.set_axis_off()
    name=('archive/' if '/archive/' in f else '')+os.path.basename(f).replace('_transformed_cropped.pcd','')
    ax.set_title(name+'\n'+', '.join(f'{v} {c}' for c,v in sorted(cnt.items())),fontsize=8)
    print(name, len(p), cnt)
fig.suptitle(f'predicted boxes (conf>={CONF}): purple inside_fillet, blue inside_corner, magenta outside_fillet, teal outside_corner; red dashed = joints estimated from the scan planes',fontsize=12)
plt.tight_layout(rect=[0,0,1,1-0.6/(4.4*NR+0.8)]); plt.savefig(outpng,dpi=60)
