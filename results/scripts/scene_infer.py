"""Full-scene inference with no manual cropping: find the table, cut out each object standing on it, and run the
cropped-part model on each object separately. Boxes are merged per scene, scored against joints and drawn.
1) RANSAC planes until one with a near-vertical normal is found (the table); its largest DBSCAN cluster gives the xy extent
2) points inside that extent from H_MIN to 15 above the plane = objects on the table (table points dropped, like the
   hand crops); DBSCAN (eps 1.0) splits them into objects; objects with fewer than MIN_PTS points, or with less than
   PLANAR of their points on their 4 largest planes (clamps, tools, fixtures), are skipped
3) each object is run through the network on its own (seed points stay dense on the part)
usage: CONF=0.3 [JOINTS=joints.json] python scene_infer.py CKPT OUT.png scene1.pcd ...
JOINTS: json of joints keyed by '<name>_transformed_cropped.pcd' (the hand-cropped scans share the scene frame)."""
import os, sys, json, numpy as np, torch, open3d as o3d
R='/home/votenet_ws/votenet'
for d in ['utils','models','custom_features','pointnet2']: sys.path.append(os.path.join(R,d))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pc_util import random_sampling
from ap_helper import parse_predictions, flip_axis_to_depth
from model_util_custom import CustomDatasetConfig
import votenet
CONF=float(os.environ.get('CONF',0.3)); CONF_RING=float(os.environ.get('CONF_RING',0.85));  # ring boxes need a higher score (false rings on plate parts score lower)
H_MIN=float(os.environ.get('H_MIN',0.5)); MIN_PTS=int(os.environ.get('MIN_PTS',1000)); PLANAR=float(os.environ.get('PLANAR',0.89))
LOW=float(os.environ.get('LOW',0.2 if os.environ.get('GROW')=='1' else 0.15)); PAD=float(os.environ.get('PAD',0))
GROW=os.environ.get('GROW','0')=='1'; GROW_EPS=float(os.environ.get('GROW_EPS',0.5))  # grow objects through connected low points instead of the footprint add-back
PIPES=os.environ.get('PIPES','1')=='1'  # also accept objects made of planes plus one cylinder (pipe parts)
MIN_XY=float(os.environ.get('MIN_XY',9)); MIN_Z=float(os.environ.get('MIN_Z',3))  # object size limits: longest side, height (0 = off)
ckpt,outpng,files=sys.argv[1],sys.argv[2],sys.argv[3:]
JX=json.load(open(os.environ['JOINTS'])) if os.environ.get('JOINTS') else {}
RX=json.load(open(os.environ['RINGS'])) if os.environ.get('RINGS') else {}  # ground-truth pipe rings: {file name: [{center, size}]}
rtot=rfound=rpred=rgood=0
cfg=CustomDatasetConfig(); _sd=torch.load(ckpt)['model_state_dict']; cfg.match_checkpoint(_sd)  # 5-class checkpoints too
net=votenet.VoteNet(num_class=cfg.num_class,num_heading_bin=cfg.num_heading_bin,num_size_cluster=cfg.num_size_cluster,
    mean_size_arr=cfg.mean_size_arr,num_proposal=256,input_feature_dim=1,vote_factor=1,sampling='seed_fps').cuda()
net.load_state_dict(_sd); net.eval()
conf=dict(remove_empty_box=True,use_3d_nms=True,nms_iou=0.25,use_old_type_nms=False,cls_nms=True,per_class_proposal=True,conf_thresh=0.05,dataset_config=cfg)

def objects(p):
    pc=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p)); rest=pc; o3d.utility.random.seed(0)
    for _ in range(6):
        m,idx=rest.segment_plane(0.3,3,2000); n=np.array(m[:3])/np.linalg.norm(m[:3])
        if abs(n[2])>0.95: break
        rest=rest.select_by_index(idx,invert=True)
    else: return []
    tp=np.asarray(rest.points)[idx]; t=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tp))
    lab=np.asarray(t.cluster_dbscan(eps=1.5,min_points=10)); tp=tp[lab==np.bincount(lab[lab>=0]).argmax()]
    lo,hi=tp[:,:2].min(0),tp[:,:2].max(0)
    h=(p@np.array(m[:3])+m[3])/np.linalg.norm(m[:3])*np.sign(m[2])
    q=p[np.all((p[:,:2]>=lo)&(p[:,:2]<=hi),1)&(h>H_MIN)&(h<15)]
    lab=np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(q)).cluster_dbscan(eps=1.0,min_points=10))
    objs=[q[lab==k] for k in range(lab.max()+1) if (lab==k).sum()>=(100 if GROW else MIN_PTS)]  # with GROW, MIN_PTS is checked after growing
    if GROW:
        # add the low points (LOW < h <= H_MIN: base-plate tops close to the table) that connect to the object through
        # other low points less than GROW_EPS apart, so a thin base plate comes back whole; the table (h < LOW) stays out
        low=p[np.all((p[:,:2]>=lo)&(p[:,:2]<=hi),1)&(h>LOW)&(h<=H_MIN)]
        if len(low):
            tree=o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(low)))
            grown=[]
            for q in objs:
                got=np.zeros(len(low),bool); front=list(q[::3])
                while front:
                    x=front.pop()
                    for i in tree.search_radius_vector_3d(x,GROW_EPS)[1]:
                        if not got[i]: got[i]=True; front.append(low[i])
                grown.append(np.vstack([q,low[got]]))
            objs=grown
        return [q for q in objs if len(q)>=MIN_PTS and planarity(q)>=PLANAR and np.ptp(q[:,:2],0).max()>=MIN_XY and np.ptp(q[:,2])>=MIN_Z]
    objs=[q for q in objs if planarity(q)>=PLANAR and np.ptp(q[:,:2],0).max()>=MIN_XY and np.ptp(q[:,2])>=MIN_Z]
    out=[]
    for q in objs:
        # points between LOW and H_MIN (base-plate top close to the table) are added back only under the object's own
        # footprint (xy grid of the object, 0.25 cells, dilated one cell), so the open table around it stays out
        cell=0.25; g0=q[:,:2].min(0)-2*cell; shape=np.ceil((q[:,:2].max(0)-g0)/cell).astype(int)+3
        occ=np.zeros(shape,bool); c=((q[:,:2]-g0)/cell).astype(int); occ[c[:,0],c[:,1]]=True
        occ=occ|np.roll(occ,1,0)|np.roll(occ,-1,0)|np.roll(occ,1,1)|np.roll(occ,-1,1)
        c=np.floor((p[:,:2]-g0)/cell).astype(int); ins=np.all((c>=0)&(c<shape),1); under=np.zeros(len(p),bool)
        under[ins]=occ[c[ins,0],c[ins,1]]
        extra=under&(h>LOW)&(h<=H_MIN)
        if PAD>0:  # also keep the table (h > -0.5) within PAD of the object's xy bounds, for models trained with a table strip
            lo_,hi_=q[:,:2].min(0)-PAD,q[:,:2].max(0)+PAD
            extra|=np.all((p[:,:2]>=lo_)&(p[:,:2]<=hi_),1)&(h>-0.5)&(h<=H_MIN)
        out.append(np.vstack([q,p[extra]]))
    return out

def planarity(q,k=4):
    # fraction of points on the 4 largest planes, plus (for pipe parts) on one cylinder fitted to the rest:
    # welded plate and pipe parts ~0.94-1.0, clamps/tools/fixtures mostly lower
    pc=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(q)); cov=0; o3d.utility.random.seed(0)
    for _ in range(k):
        if len(pc.points)<30: break
        m,idx=pc.segment_plane(0.15,3,500); cov+=len(idx); pc=pc.select_by_index(idx,invert=True)
    if PIPES and len(pc.points)>=100: cov+=cylinder_inliers(np.asarray(pc.points))
    return cov/len(q)

def cylinder_inliers(r, tol=0.15):
    # points within tol of one cylinder: axis = direction the surface normals are perpendicular to,
    # then a least-squares circle in the plane across the axis
    pc=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(r)); pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(20))
    nrm=np.asarray(pc.normals); w,v=np.linalg.eigh(nrm.T@nrm); ax=v[:,0]
    e1=np.cross(ax,[1,0,0] if abs(ax[0])<0.9 else [0,1,0]); e1/=np.linalg.norm(e1); e2=np.cross(ax,e1)
    x,y=r@e1,r@e2; best=0
    for _ in range(3):  # refit on the inliers twice to shed outliers
        A=np.c_[2*x,2*y,np.ones_like(x)]; sel=np.ones(len(x),bool) if best==0 else inl
        if sel.sum()<10: break
        (cx,cy,c0),*_=np.linalg.lstsq(A[sel],(x*x+y*y)[sel],rcond=None); rad=np.sqrt(max(c0+cx*cx+cy*cy,1e-9))
        inl=np.abs(np.hypot(x-cx,y-cy)-rad)<tol; best=inl.sum()
    return int(best) if 0.3<rad<6 else 0

def predict(p):
    np.random.seed(0)  # same sampling for an object whatever else is in the scene
    h=p[:,2]-np.percentile(p[:,2],0.99); pc=random_sampling(np.c_[p,h],40000)[None].astype(np.float32)
    with torch.no_grad(): ep=net({'point_clouds':torch.from_numpy(pc).cuda()})
    ep['point_clouds']=torch.from_numpy(pc).cuda()
    return [(cfg.class2type[c],flip_axis_to_depth(b),s) for c,b,s in parse_predictions(ep,conf)[0]
            if s>=(CONF_RING if cfg.class2type[c]=='circular_fillet' else CONF)]

# scoring: same rules as real_score.py
def axis(c):
    E=[c[1]-c[0],c[3]-c[0],c[4]-c[0]]; e=max(E,key=np.linalg.norm); return e/np.linalg.norm(e), np.linalg.norm(e)
def along(box,j):
    p0,p1=np.array(j['p0']),np.array(j['p1']); d=(p1-p0)/np.linalg.norm(p1-p0); a,_=axis(box)
    if abs(a@d)<np.cos(np.radians(20)): return None
    o=box[0]; A=np.stack([box[1]-box[0],box[3]-box[0],box[4]-box[0]],1); n=np.linalg.norm(A,axis=0)
    t=np.linalg.solve(A,(p0+np.outer(np.linspace(0,1,100),p1-p0)-o).T)*n[:,None]
    return np.all((t>=-0.25)&(t<=n[:,None]+0.25),0)
def box_on_joint(b,j):
    m=along(b,j); L=np.linalg.norm(np.array(j['p1'])-np.array(j['p0']))
    return m is not None and m.mean()*L>=0.5*min(axis(b)[1],L)
def joint_covered(boxes,j):
    cov=np.zeros(100,bool)
    for b in boxes:
        m=along(b,j)
        if m is not None: cov|=m
    return cov.mean()>=0.5

col={'inside_fillet':'purple','outside_fillet':'magenta','inside_corner':'blue','outside_corner':'teal','inside_outside_corner':'gray','circular_fillet':'orange'}
NC=int(os.environ.get("NCOL",5 if len(files)>6 else len(files))); NR=-(-len(files)//NC)
fig=plt.figure(figsize=(4.8*NC,4.4*NR+0.8)); np.random.seed(0)
tot=found=npred=good=other=vt=vf=0; per=[]
for k,f in enumerate(files):
    p=np.asarray(o3d.io.read_point_cloud(f).points); objs=objects(p); P=[]
    for q in objs: P+=predict(q)
    key=os.path.basename(f).replace('_transformed.pcd','_transformed_cropped.pcd'); J=JX.get(key)
    fil=[b for c,b,s in P if c=='inside_fillet']; other+=len(P)-len(fil)
    if J is not None:
        hit=[joint_covered(fil,j) for j in J]; ok=[any(box_on_joint(b,j) for j in J) for b in fil]
        isv=[abs(j['p1'][2]-j['p0'][2])>0.8*np.linalg.norm(np.array(j['p1'])-np.array(j['p0'])) for j in J]
        tot+=len(J); found+=sum(hit); npred+=len(fil); good+=sum(ok); vt+=sum(isv); vf+=sum(h for h,v in zip(hit,isv) if v)
        per.append(f"{key.replace('_transformed_cropped.pcd','')}:{sum(hit)}/{len(J)}")
    G=RX.get(os.path.basename(f))
    if G is not None:
        # a ring is found by a circular_fillet box whose center is within 30% of the ring width of the true center
        # and whose width is 0.5-2x the true width
        cb=[b for c,b,s in P if c=='circular_fillet']
        if os.environ.get('RING_SCORES'): print('   ring boxes (score, on a ring, width/true width):',[(round(float(s_),2),any(np.linalg.norm(b.mean(0)-np.array(g['center']))<0.3*max(g['size'][:2]) for g in G),round(float(np.ptp(b[:,:2],0).max()/max(G[0]['size'][:2])),2)) for c,b,s_ in P if c=='circular_fillet'])
        def hit(b,g):
            w=max(g['size'][:2]); bw=np.ptp(b[:,:2],0).max()
            return np.linalg.norm(b.mean(0)-np.array(g['center']))<0.3*w and 0.5<bw/w<2
        rtot+=len(G); rfound+=sum(any(hit(b,g) for b in cb) for g in G); rpred+=len(cb); rgood+=sum(any(hit(b,g) for g in G) for b in cb)
    ax=fig.add_subplot(NR,NC,k+1,projection='3d',computed_zorder=False)
    if objs:  # zoom on the kept objects (+6 around them) so the boxes are visible
        a=np.vstack(objs); lo,hi=a.min(0)-[6,6,2],a.max(0)+[6,6,2]; p=p[np.all((p>=lo)&(p<=hi),1)]
    ax.scatter(*p.T,s=0.3,c='0.7',alpha=0.4,zorder=1)
    for q in objs: ax.scatter(*q.T,s=0.4,c='0.3',alpha=0.6,zorder=2)
    cnt={}
    for c,b,s in P:
        cnt[c]=cnt.get(c,0)+1
        for i,j in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]: ax.plot(*np.c_[b[i],b[j]],c=col[c],lw=2,zorder=10)
    for j in J or []: ax.plot(*np.c_[j['p0'],j['p1']],c='red',lw=1.2,ls='--',zorder=11)
    ax.view_init(*[float(v) for v in os.environ.get('VIEW','35,-60').split(',')]); ax.set_box_aspect(np.ptp(p,0)); ax.set_axis_off()
    ax.set_title(os.path.basename(f).replace('_transformed.pcd','')+f' ({len(objs)} objects)\n'+', '.join(f'{v} {c}' for c,v in sorted(cnt.items())),fontsize=8)
    print(f'{os.path.basename(f)[:40]:40s} objects {[len(q) for q in objs]} boxes {cnt}',flush=True)
fig.suptitle(f'automatic table removal + per-object inference (conf>={CONF}); dark points = objects found on the table; purple inside_fillet, blue inside_corner, magenta outside_fillet, teal outside_corner; red dashed = joints',fontsize=11)
plt.tight_layout(rect=(0,0,1,0.97)); plt.savefig(outpng,dpi=90)
if tot: print(f'[scenes] joints found {found}/{tot} ({found/tot:.2f}) | fillet boxes on a joint {good}/{npred} ({good/max(npred,1):.2f}) | other-class boxes {other} | vertical joints {vf}/{vt}, horizontal {found-vf}/{tot-vt} | conf>={CONF}')
if per: print('   ',' '.join(per))
if rtot: print(f'[rings] rings found {rfound}/{rtot} | circular_fillet boxes on a ring {rgood}/{rpred} | conf>={CONF}')
