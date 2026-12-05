"""Figures for the project front page (top-level README.md), written to results/figures/.
usage: python make_figures.py dataset                       synthetic parts, tiled, with ground-truth labels
       python make_figures.py real CKPT                     close-ups of detections on cropped RealSense scans
       python make_figures.py scene CKPT                    full-scene pipeline: raw scan -> objects -> detections
       python make_figures.py pipes CKPT                    detections on the pipe test scenes (6-class models)
env: DATA (synthetic CustomFeatures dir), CONF (0.3)"""
import os, sys, glob, json, numpy as np, torch, open3d as o3d
R='/home/votenet_ws/votenet'
for d in ['utils','models','custom_features','pointnet2']: sys.path.append(os.path.join(R,d))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from box_util import get_3d_box
from ap_helper import flip_axis_to_camera, flip_axis_to_depth, parse_predictions
from pc_util import random_sampling
from model_util_custom import CustomDatasetConfig
OUT=os.path.join(R,'results','figures'); os.makedirs(OUT,exist_ok=True)
CONF=float(os.environ.get('CONF',0.3))
COL={'inside_fillet':'#8a3ffc','inside_corner':'#0f62fe','outside_fillet':'#d02670','outside_corner':'#007d79',
     'inside_outside_corner':'#6f6f6f','circular_fillet':'#ff832b'}
EDGES=[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
cfg=CustomDatasetConfig()

def label_corners(bb):
    return flip_axis_to_depth(get_3d_box(bb[3:6],tuple(bb[6:9]),flip_axis_to_camera(bb[None,:3])[0]))

def draw_box(ax,c,color,lw=2.0):
    for i,j in EDGES: ax.plot(*np.c_[c[i],c[j]],c=color,lw=lw,zorder=10,solid_capstyle='round')

def draw_points(ax,p,s=0.6,base=0.35,alpha=0.6):
    # grey points, lighter with height, so surfaces read as shapes
    z=(p[:,2]-p[:,2].min())/max(np.ptp(p[:,2]),1e-6)
    ax.scatter(*p.T,s=s,c=plt.cm.Greys(0.85-base*z),alpha=alpha,linewidths=0,zorder=1)

def frame(ax,p,view=(30,-60),title=None,pad=0.3):
    lo,hi=p.min(0)-pad,p.max(0)+pad; ax.set_xlim(lo[0],hi[0]); ax.set_ylim(lo[1],hi[1]); ax.set_zlim(lo[2],hi[2])
    ax.set_box_aspect(hi-lo); ax.view_init(*view); ax.set_axis_off()
    if title: ax.set_title(title,fontsize=10,pad=-4)

def legend(fig,classes,extra=()):
    h=[Line2D([0],[0],color=COL[c],lw=3,label=c.replace('_',' ')) for c in classes]+list(extra)
    fig.legend(handles=h,loc='lower center',ncol=len(h),frameon=False,fontsize=11)

def load_net(ckpt):
    import votenet
    c=CustomDatasetConfig(); sd=torch.load(ckpt)['model_state_dict']; c.match_checkpoint(sd)
    net=votenet.VoteNet(num_class=c.num_class,num_heading_bin=c.num_heading_bin,num_size_cluster=c.num_size_cluster,
        mean_size_arr=c.mean_size_arr,num_proposal=256,input_feature_dim=1,vote_factor=1,sampling='seed_fps').cuda()
    net.load_state_dict(sd); net.eval(); return net,c

def predict(net,c,p):
    np.random.seed(0); h=p[:,2]-np.percentile(p[:,2],0.99); pc=random_sampling(np.c_[p,h],40000)[None].astype(np.float32)
    with torch.no_grad(): ep=net({'point_clouds':torch.from_numpy(pc).cuda()})
    ep['point_clouds']=torch.from_numpy(pc).cuda()
    conf=dict(remove_empty_box=True,use_3d_nms=True,nms_iou=0.25,use_old_type_nms=False,cls_nms=True,per_class_proposal=True,conf_thresh=0.05,dataset_config=c)
    return [(c.class2type[k],flip_axis_to_depth(b),s) for k,b,s in parse_predictions(ep,conf)[0] if s>=(0.85 if c.class2type[k]=='circular_fillet' else CONF)]

def fig_dataset():
    D=os.environ.get('DATA','/home/votenet_ws/data_p1_20261205/CustomFeatures')
    rng=np.random.default_rng(3); rows=[('2plateA','2-plate parts'),('3plateA','3-plate parts'),('1plateA','1-plate parts (rounded edges)'),('pipeA','pipe on a plate')]
    rows=[r for r in rows if glob.glob(f'{D}/data/*_{r[0]}_bbox.npy')]
    NC=6; fig=plt.figure(figsize=(3.4*NC,3.3*len(rows)+0.6)); seen=set()
    for r,(pt,name) in enumerate(rows):
        fs=sorted(glob.glob(f'{D}/data/*_{pt}_bbox.npy')); pick=rng.choice(len(fs),NC,replace=False)
        for k,i in enumerate(pick):
            n=fs[i][:-9]; v=np.load(n+'_vert.npy')[:,:3]; bb=np.load(fs[i])
            ax=fig.add_subplot(len(rows),NC,r*NC+k+1,projection='3d',computed_zorder=False)
            v=v[rng.random(len(v))<min(1,15000/len(v))] if len(v)>15000 else v
            draw_points(ax,v,s=0.9,alpha=0.8)
            for b in bb:
                t=cfg.class2type[cfg.id2class[int(b[9])]]; seen.add(t); draw_box(ax,label_corners(b),COL[t],lw=1.6)
            frame(ax,v,view=(32,-55))
            if k==0: ax.text2D(-0.05,0.5,name,transform=ax.transAxes,rotation=90,va='center',fontsize=12)
    fig.suptitle('Synthetic training parts with their labels (single camera view, noise, random sizes and layouts)',fontsize=14)
    legend(fig,[c for c in COL if c in seen]); plt.tight_layout(rect=(0.01,0.04,1,0.96))
    plt.savefig(f'{OUT}/dataset_tiles.png',dpi=90); print('wrote',f'{OUT}/dataset_tiles.png')

def fig_real(ckpt):
    net,c=load_net(ckpt); SRC='/votenet/custom_features/CustomFeatures/sensor_data/realsense_images'
    J=json.load(open('/home/votenet_ws/real_scans_200_realsense/joints.json'))
    picks=[('2plateB_fig1',(30,-60)),('2plateD_fig6',(30,-60)),('2plateC_fig2',(30,-60)),
           ('3plateA_fig1',(30,-125)),('3plateA_fig3',(30,-125)),('3plateA_fig5',(30,-125))]
    fig=plt.figure(figsize=(18,11)); seen=set()
    for k,(n,view) in enumerate(picks):
        f=f'{SRC}/{n}_transformed_cropped.pcd'; p=np.asarray(o3d.io.read_point_cloud(f).points); P=predict(net,c,p)
        ax=fig.add_subplot(2,3,k+1,projection='3d',computed_zorder=False); draw_points(ax,p,s=7,alpha=0.9)
        for j in J.get(os.path.basename(f),[]): ax.plot(*np.c_[j['p0'],j['p1']],c='red',lw=1,ls=(0,(3,3)),zorder=11)
        cnt={}
        for t,b,s in P: draw_box(ax,b,COL[t],lw=1.8); seen.add(t); cnt[t]=cnt.get(t,0)+1
        frame(ax,p,view=view,title=f"{n}  ({', '.join(f'{v} {t.replace('_',' ')}' for t,v in sorted(cnt.items()))})")
    fig.suptitle(f'Detections on real RealSense scans (hand-cropped), conf >= {CONF}',fontsize=15)
    legend(fig,[t for t in COL if t in seen],[Line2D([0],[0],color='red',lw=1,ls=(0,(3,3)),label='weld joint (from scan planes)')])
    plt.tight_layout(rect=(0,0.05,1,0.95)); plt.savefig(f'{OUT}/real_closeups.png',dpi=90); print('wrote',f'{OUT}/real_closeups.png')

def scene_objects(p,**over):
    # same steps as scene_infer.py (its defaults, or the given overrides), kept here so the figure can show what is dropped
    sys.argv=[sys.argv[0],'x','x']; src=open(os.path.join(R,'results/scripts/scene_infer.py')).read()
    g={'np':np,'o3d':o3d,'os':os,'H_MIN':0.5,'LOW':0.15,'PAD':0,'MIN_PTS':1000,'PLANAR':0.89,'MIN_XY':9,'MIN_Z':3,'PIPES':True,'GROW':False,'GROW_EPS':0.5}; g.update(over)
    exec(src[src.index('def objects'):src.index('def predict')],g); keep=g['objects'](p)
    g['PLANAR']=0; g['MIN_XY']=0; g['MIN_Z']=0; allo=g['objects'](p); return keep,allo

def fig_scene(ckpt,name='3plateA_fig4'):
    net,c=load_net(ckpt); f=f'/votenet/custom_features/CustomFeatures/demo_files/idetc2025_scans/transFormed/{name}_transformed.pcd'
    p=np.asarray(o3d.io.read_point_cloud(f).points); keep,allo=scene_objects(p); q=keep[0]; P=predict(net,c,q)
    fig=plt.figure(figsize=(20,7))
    ax=fig.add_subplot(1,3,1,projection='3d',computed_zorder=False); s=p[::2]; draw_points(ax,s,s=0.8,alpha=0.85)
    frame(ax,s,view=(35,-60),title='1. raw RealSense scene')
    ax=fig.add_subplot(1,3,2,projection='3d',computed_zorder=False); a=np.vstack(allo); lo,hi=a.min(0)-[4,4,1],a.max(0)+[4,4,1]
    s=p[np.all((p>=lo)&(p<=hi),1)][::2]; ax.scatter(*s.T,s=0.6,c='0.7',alpha=0.5,linewidths=0)
    for o in allo:
        kept=any(len(o)==len(k) and np.allclose(o[:5],k[:5]) for k in keep) or any(np.allclose(o.mean(0),k.mean(0),atol=0.5) for k in keep)
        ax.scatter(*o.T,s=1.5,c='#24a148' if kept else '#da1e28',alpha=0.9,linewidths=0)
    frame(ax,s,view=(35,-60),title='2. table removed, objects found\n(green = welded part kept, red = clamps/tools dropped)')
    ax=fig.add_subplot(1,3,3,projection='3d',computed_zorder=False); draw_points(ax,q,s=6,alpha=0.9); seen=set()
    for t,b,s_ in P: draw_box(ax,b,COL[t],lw=2.4); seen.add(t)
    frame(ax,q,view=(30,-55),title='3. detections on the kept part')
    fig.suptitle(f'Full scene without hand cropping: {name}',fontsize=15); legend(fig,[t for t in COL if t in seen])
    plt.tight_layout(rect=(0,0.06,1,0.95)); plt.savefig(f'{OUT}/full_scene_pipeline.png',dpi=90); print('wrote',f'{OUT}/full_scene_pipeline.png')

def fig_pipes(ckpt):
    net,c=load_net(ckpt); T='/home/votenet_ws/pipe_scenes'; G=json.load(open(f'{T}/rings.json'))
    names=sorted(G)[::2]; fig=plt.figure(figsize=(18,11)); seen=set()
    for k,n in enumerate(names):
        p=np.asarray(o3d.io.read_point_cloud(f'{T}/{n}').points); keep,_=scene_objects(p,GROW=True,LOW=0.2,MIN_XY=5)
        g=G[n][0]; gc=np.array(g['center']); q=min(keep,key=lambda o:np.linalg.norm(o.mean(0)[:2]-gc[:2])) if keep else None
        ax=fig.add_subplot(2,3,k+1,projection='3d',computed_zorder=False)
        if q is None: ax.set_axis_off(); ax.set_title(n+' (pipe part not kept)',fontsize=10); continue
        P=predict(net,c,q); draw_points(ax,q,s=6,alpha=0.9)
        for t,b,s_ in P: draw_box(ax,b,COL[t],lw=2.4); seen.add(t)
        frame(ax,q,view=(30,-60),title=n.replace('_pipe.pcd','')+' + synthetic pipe')
    fig.suptitle(f'circular_fillet detections: synthetic pipe parts placed on real table scans (full-scene pipeline), conf >= {CONF}, rings >= 0.85',fontsize=14)
    legend(fig,[t for t in COL if t in seen]); plt.tight_layout(rect=(0,0.05,1,0.95))
    plt.savefig(f'{OUT}/pipe_closeups.png',dpi=90); print('wrote',f'{OUT}/pipe_closeups.png')

if __name__=='__main__':
    what=sys.argv[1]; ck=sys.argv[2] if len(sys.argv)>2 else None
    {'dataset':lambda:fig_dataset(),'real':lambda:fig_real(ck),'scene':lambda:fig_scene(ck),'pipes':lambda:fig_pipes(ck)}[what]()
