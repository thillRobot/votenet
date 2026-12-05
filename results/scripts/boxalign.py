import sys, numpy as np, glob, collections
sys.path += ['/home/votenet_ws/votenet/utils','/home/votenet_ws/votenet/custom_features','/home/votenet_ws/votenet/models']
from model_util_custom import CustomDatasetConfig
from box_util import get_3d_box, box3d_iou_oriented
from ap_helper import flip_axis_to_camera, flip_axis_to_depth
cfg=CustomDatasetConfig(); D=sys.argv[1]
st=collections.defaultdict(list); overl=0
for f in sorted(glob.glob(D+'/data/*_bbox.npy')):
    n=f[:-9]; b=np.load(f); v=np.load(n+'_vert.npy')[:,:3]; ins=np.load(n+'_ins_label.npy')
    ids=sorted(set(ins.tolist())-{0}); assert len(ids)==len(b),(n,len(ids),len(b))
    C=[]
    for k,bb in enumerate(b):
        cls=cfg.class2type[cfg.id2class[int(bb[9])]]
        c=flip_axis_to_depth(get_3d_box(bb[3:6],tuple(bb[6:9]),flip_axis_to_camera(bb[None,:3])[0])); C.append(c)
        o=c[0]; A=np.stack([c[1]-c[0],c[3]-c[0],c[4]-c[0]],1); p=v[ins==ids[k]]
        t=np.linalg.solve(A,(p-o).T); vc=0.5*(p.min(0)+p.max(0))
        st[(n.split('_')[-1],cls)].append((np.all((t>-0.02)&(t<1.02),0).mean(),len(p),bb[3:6],np.linalg.norm(vc-bb[:3])))
    for a in range(len(C)):
        for c2 in range(a+1,len(C)):
            if box3d_iou_oriented(C[a],C[c2])[0]>0.01: overl+=1
for k,L in sorted(st.items()):
    f=np.array([x[0] for x in L]); sz=np.array([np.sort(x[2]) for x in L])
    print(k,'n=%d pts-in-box min %.2f | npts median %d min %d | sorted size median %s min %s | vote offset max %.3f'%(len(L),f.min(),np.median([x[1] for x in L]),min(x[1] for x in L),np.median(sz,0).round(2),sz.min(0).round(2),max(x[3] for x in L)))
print('overlapping label box pairs (IoU>0.01):',overl)
