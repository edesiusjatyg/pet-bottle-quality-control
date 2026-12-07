"""Aquviva-specific, image-only localization. No filename/label/split inputs.

The blue/purple cap anchors a connected-edge bottle proposal. Fallbacks and
missing measurements remain explicit; a heuristic is not a segmentation GT.
"""
from __future__ import annotations
import math
import cv2
import numpy as np
from PIL import Image, ImageOps

HEIGHT = 512


def preprocessing_config(value=None):
    """Serializable ROI settings. Missing settings preserve legacy predictions."""
    config = {'clahe_edge': 0.0, 'clahe_cap': 0.0, 'tile': 8}
    if value is not None:
        unknown = set(value) - set(config)
        if unknown:
            raise ValueError(f'Unknown preprocessing settings: {sorted(unknown)}')
        config.update(value)
    for key in ['clahe_edge', 'clahe_cap']:
        config[key] = float(config[key])
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    tile = config['tile']
    if isinstance(tile, bool) or not isinstance(tile, (int, np.integer)) or tile < 1:
        raise ValueError('CLAHE tile must be a positive integer')
    config['tile'] = int(tile)
    return config


def letterbox(rgb, size=224):
    return np.array(ImageOps.pad(Image.fromarray(rgb), (size, size),
        method=Image.Resampling.LANCZOS, color=(128,128,128)))


def _clahe_l(rgb,clip,tile=8):
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    lab[:,:,0]=cv2.createCLAHE(clip,(tile,tile)).apply(lab[:,:,0])
    return cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)


def locate(rgb,clahe_edge=0,clahe_cap=0,tile=8):
    """clahe_edge/clahe_cap: CLAHE clip limit applied to the lightness channel before
    Canny edges / before cap HSV masking (0 = off, the shipped behaviour). The returned
    crop always comes from the original pixels."""
    h,w = rgb.shape[:2]
    hsv=cv2.cvtColor(_clahe_l(rgb,clahe_cap,tile) if clahe_cap else rgb,cv2.COLOR_RGB2HSV)
    blue=((hsv[:,:,0]>=92)&(hsv[:,:,0]<=128)&(hsv[:,:,1]>=95)&(hsv[:,:,2]>=35)).astype(np.uint8)*255
    blue=cv2.morphologyEx(blue,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(blue,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    caps=[]
    for c in contours:
        x,y,bw,bh=cv2.boundingRect(c);area=cv2.contourArea(c)
        if not (.00008<=area/(h*w)<=.025 and .12*w<x+bw/2<.88*w):continue
        if max(bw,bh)> .22*max(h,w) or min(bw,bh)<3:continue
        # Compact candidates; cap can appear near bottom in rotated photos.
        fill=area/(bw*bh)
        if fill<.28 or max(bw,bh)/min(bw,bh)>4:continue
        local_mask=np.zeros((h,w),np.uint8);cv2.drawContours(local_mask,[c],-1,1,-1)
        median_v=float(np.median(hsv[:,:,2][local_mask>0]))
        score=np.sqrt(area)*fill*(1-median_v/300)**3/(1+2*abs((x+bw/2)/w-.5))
        caps.append((score,(x,y,bw,bh),c))
    if not caps:
        # Pale caps in low-saturation captures: retry without admitting a large
        # uniformly blue background component.
        pale=((hsv[:,:,0]>=92)&(hsv[:,:,0]<=128)&(hsv[:,:,1]>=50)&(hsv[:,:,2]>=35)).astype(np.uint8)*255
        cc,_=cv2.findContours(pale,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in cc:
            x,y,bw,bh=cv2.boundingRect(c);area=cv2.contourArea(c)
            if .0001<area/(h*w)<.018 and .12*w<x+bw/2<.88*w and min(bw,bh)>=3 and max(bw,bh)<.20*max(h,w):
                caps.append((area/(1+3*abs((x+bw/2)/w-.5)),(x,y,bw,bh),c))
        if not caps:
            return rgb.copy(),{'roi_found':0,'axis_found':0,'fallback':1,'reason':'cap_not_found',
                'axis_angle_deg':None,'bbox':[0,0,w,h]},np.ones((h,w),bool)
    _,cap,cap_c=max(caps,key=lambda x:x[0]);cx=cap[0]+cap[2]/2;cy=cap[1]+cap[3]/2
    diameter=max(cap[2],cap[3])
    gray=cv2.cvtColor(_clahe_l(rgb,clahe_edge,tile) if clahe_edge else rgb,cv2.COLOR_RGB2GRAY)
    edge=cv2.Canny(cv2.GaussianBlur(gray,(3,3),0),30,100)
    joined=cv2.morphologyEx(edge,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8),iterations=2)
    joined=cv2.dilate(joined,np.ones((3,3),np.uint8))
    n,labels,stats,centers=cv2.connectedComponentsWithStats(joined,8)
    candidates=[]
    for idx in range(1,n):
        x,y,bw,bh,area=stats[idx]
        # Require a body-sized component near the detected cap.
        dx=max(x-cx,0,cx-(x+bw));dy=max(y-cy,0,cy-(y+bh))
        distance=np.hypot(dx,dy)/diameter
        if distance>1.1 or max(bw,bh)<3*diameter or bw*bh>.85*h*w:continue
        if area<diameter**2:continue
        score=area/(1+distance*4)
        candidates.append((score,idx))
    if not candidates:
        # Transparent bottle edges can be disconnected. A cap-centered proposal
        # preserves the whole bottle rather than silently using a label crop.
        x0=max(0,int(cx-1.55*diameter));x1=min(w,int(cx+1.55*diameter))
        y0=max(0,int(cy-.65*diameter));y1=min(h,int(cy+10*diameter))
        crop=rgb[y0:y1,x0:x1].copy();hh,ww=crop.shape[:2]
        crop=cv2.resize(crop,(max(16,round(ww*HEIGHT/hh)),HEIGHT))
        mask=np.zeros(crop.shape[:2],np.uint8)
        cv2.ellipse(mask,(mask.shape[1]//2,HEIGHT//2),(max(2,int(mask.shape[1]*.38)),int(HEIGHT*.48)),0,0,360,1,-1)
        return crop,{'roi_found':1,'axis_found':0,'fallback':0,'reason':'cap_prior_axis_unknown',
            'axis_angle_deg':None,'cap':list(map(int,cap)),'bbox':[x0,y0,x1,y1],
            'cap_diameter_canonical':float(diameter*HEIGHT/hh)},mask>0
    _,idx=max(candidates)
    ys,xs=np.nonzero(labels==idx);points=np.c_[xs,ys].astype(float)
    centered=points-points.mean(0)
    values,vectors=np.linalg.eigh(centered.T@centered)
    axis=vectors[:,-1]
    if np.dot(axis,points.mean(0)-np.array([cx,cy]))<0:axis=-axis
    # Cap-to-body direction disambiguates PCA's sign, including horizontal views.
    angle=float(np.degrees(np.arctan2(axis[1],axis[0]))-90)
    mat=cv2.getRotationMatrix2D((cx,cy),angle,1)
    # OpenCV positive rotation subtracts angle from vector direction.
    transformed=cv2.transform(points[None].astype(np.float32),mat)[0]
    cap_points=cv2.transform(cap_c.reshape(1,-1,2).astype(np.float32),mat)[0]
    allp=np.concatenate([transformed,cap_points])
    lo=allp.min(0);hi=allp.max(0)
    margin=max(4.,diameter*.25)
    lo-=margin;hi+=margin
    outw,outh=np.ceil(hi-lo).astype(int)
    if outw<8 or outh<16:return rgb.copy(),{'roi_found':0,'axis_found':0,'fallback':1,'reason':'bad_geometry','bbox':[0,0,w,h]},np.ones((h,w),bool)
    mat[:,2]-=lo
    crop=cv2.warpAffine(rgb,mat,(int(outw),int(outh)),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    # A conservative outline from the connected edges; never call it a GT mask.
    component=(labels==idx).astype(np.uint8)*255
    mask=cv2.warpAffine(component,mat,(int(outw),int(outh)),flags=cv2.INTER_NEAREST)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    filled=np.zeros_like(mask)
    for c in contours:cv2.drawContours(filled,[c],-1,255,-1)
    scale=HEIGHT/outh
    nw=max(16,int(round(outw*scale)))
    crop=cv2.resize(crop,(nw,HEIGHT),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
    filled=cv2.resize(filled,(nw,HEIGHT),interpolation=cv2.INTER_NEAREST)>0
    x,y,bw,bh=stats[idx][:4]
    info={'roi_found':1,'axis_found':1,'fallback':0,'reason':'cap_anchored_edges',
        'axis_angle_deg':angle,'cap':list(map(int,cap)), 'bbox':[int(x),int(y),int(x+bw),int(y+bh)],
        'canonical_height':HEIGHT,'affine_original_to_crop':(mat*np.array([[scale,scale,scale],[scale,scale,scale]])).tolist(),
        'cap_diameter_canonical':float(diameter*scale)}
    return crop,info,filled


def prepare(rgb, mode='roi', preprocessing=None):
    if mode=='full':return rgb.copy(),{'roi_found':0,'axis_found':0,'fallback':0},np.ones(rgb.shape[:2],bool)
    if mode not in ['roi','roi_clahe']:raise ValueError(mode)
    crop,info,mask=locate(rgb, **preprocessing_config(preprocessing))
    # Even fallback sizes are normalized for scale consistency, but flagged.
    if info['fallback']:
        scale=HEIGHT/crop.shape[0];crop=cv2.resize(crop,(max(16,round(crop.shape[1]*scale)),HEIGHT))
        mask=np.ones(crop.shape[:2],bool)
    if mode=='roi_clahe':
        lab=cv2.cvtColor(crop,cv2.COLOR_RGB2LAB)
        lab[:,:,0]=cv2.createCLAHE(2,(8,8)).apply(lab[:,:,0])
        crop=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    return crop,info,mask


def label_region(roi, body_mask, axis_found):
    """Find opaque paper supported by colored ink within the bottle outline.

    Cap and base are excluded. A missing angle remains NaN, not an aligned label.
    """
    h,w=roi.shape[:2];hsv=cv2.cvtColor(roi,cv2.COLOR_RGB2HSV)
    allowed=body_mask.astype(np.uint8)*255
    allowed[:int(.16*h)]=0;allowed[int(.70*h):]=0
    allowed[:,:int(.08*w)]=0;allowed[:,int(.92*w):]=0
    # Ink, including small blue/red regions on the reverse label. Reflections
    # of purple backgrounds are excluded by the restricted hue intervals.
    ink=(((hsv[:,:,0]<30)|(hsv[:,:,0]>172)|((hsv[:,:,0]>92)&(hsv[:,:,0]<125)))
        &(hsv[:,:,1]>85)&(hsv[:,:,2]>65)&(allowed>0)).astype(np.uint8)
    lab=cv2.cvtColor(roi,cv2.COLOR_RGB2LAB).astype(float)
    k=max(2,int(.08*w))
    bg=np.median(np.concatenate([lab[:,:k],lab[:,-k:]],axis=1),axis=1)
    difference=np.linalg.norm(lab-bg[:,None,:],axis=2)
    ink[(difference<22)]=0
    # Printed strokes have local dark contrast. Uniform red reflections through
    # an unlabeled transparent bottle must not count as printed label ink.
    v=hsv[:,:,2].astype(float)
    local=cv2.GaussianBlur(v,(0,0),max(2,.035*w))
    ink[(v>local-7)]=0
    ink_join=cv2.morphologyEx(ink*255,cv2.MORPH_CLOSE,np.ones((5,max(3,int(.08*w))|1),np.uint8))
    ink_contours,_=cv2.findContours(ink_join,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    ink_boxes=[]
    for cc in ink_contours:
        ix,iy,iw,ih=cv2.boundingRect(cc)
        if iw>.15*w and ih>.02*h and ih<.35*h:
            ink_boxes.append((cv2.contourArea(cc)/(1+3*abs((iy+ih/2)/h-.4)),(ix,iy,iw,ih)))
    if ink_boxes:
        _,(ix,iy,iw,ih)=max(ink_boxes)
        support=np.zeros_like(allowed)
        support[max(0,iy-int(.055*h)):min(h,iy+ih+int(.055*h)),max(0,ix-int(.12*w)):min(w,ix+iw+int(.12*w))]=255
        allowed=cv2.bitwise_and(allowed,support)
    threshold=max(95,float(np.percentile(hsv[:,:,2][allowed>0],65))) if allowed.any() else 145
    white=((hsv[:,:,1]<105)&(hsv[:,:,2]>=threshold)&(allowed>0)).astype(np.uint8)*255
    # Close print holes, without bridging the entire bright image background.
    kw=max(3,int(.06*w))|1
    white=cv2.morphologyEx(white,cv2.MORPH_CLOSE,np.ones((5,kw),np.uint8))
    contours,_=cv2.findContours(white,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for c in contours:
        cm=np.zeros((h,w),np.uint8);cv2.drawContours(cm,[c],-1,1,-1)
        x,y,bw,bh=cv2.boundingRect(c);area=cv2.contourArea(c)
        nink=int(ink[cm>0].sum())
        if area<.006*h*w or area>.40*h*w or bw<.22*w or bh<.025*h:continue
        if nink<max(10,.005*area):continue
        paper_s=float(np.median(hsv[:,:,1][cm>0]))
        blue_print=((hsv[:,:,0]>=92)&(hsv[:,:,0]<=135)&(hsv[:,:,1]>85)&(cm>0)).sum()
        bg_v=np.median(np.concatenate([hsv[y:y+bh,:k,2],hsv[y:y+bh,-k:,2]],axis=1))
        paper_contrast=float(np.median(hsv[:,:,2][cm>0])-bg_v)
        if paper_s>80 and blue_print<10 and paper_contrast<5:continue
        score=area*(nink/area)**.3/(1+3*abs((y+bh/2)/h-.40))
        candidates.append((score,c,cm,(x,y,bw,bh),nink))
    mask=np.zeros((h,w),bool);angle=np.nan
    if not candidates:
        return mask,{'label_found':0.,'label_angle_relative_deg':angle,'label_angle_valid':0.,
            'label_area_ratio':np.nan,'label_ink_ratio':float(ink.sum()/max(1,allowed.sum()/255)),
            'label_box':None,'label_angle_support':0}
    _,c,cm,box,nink=max(candidates,key=lambda x:x[0]);mask=cm>0
    x,y,bw,bh=box
    # Fit actual top/bottom paper boundaries, excluding extreme rounded edges.
    angles=[]
    for upper in [True,False]:
        pts=[]
        for xx in range(x+int(.15*bw),x+int(.85*bw)):
            yy=np.flatnonzero(mask[:,xx])
            if len(yy):pts.append((xx,yy[0] if upper else yy[-1]))
        if len(pts)<8:continue
        pts=np.array(pts,float)
        vx,vy,_,_=cv2.fitLine(pts.astype(np.float32),cv2.DIST_HUBER,0,.01,.01).ravel()
        aa=float(np.degrees(np.arctan2(vy,vx)));aa=(aa+90)%180-90
        residual=np.median(np.abs(pts[:,1]-(pts[:,0]-np.median(pts[:,0]))*vy/max(vx,1e-6)-np.median(pts[:,1])))
        if abs(aa)<=45 and residual<.045*h:angles.append(aa)
    if axis_found and angles:angle=float(np.median(angles))
    return mask,{'label_found':1.,'label_angle_relative_deg':angle,'label_angle_valid':float(np.isfinite(angle)),
        'label_area_ratio':float(mask.mean()),'label_ink_ratio':nink/max(1,int(mask.sum())),
        'label_box':list(map(int,box)),'label_angle_support':len(angles)}
