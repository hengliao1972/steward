"""Small metric landmarks in the Panda base from one fixed calibrated RGB-D image."""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from steward.math3d import matrix_from_quat


def _visible_sets(mask):
    ids, count = label(mask, structure=np.ones((3, 3)))
    for i in range(1, count + 1):
        if np.count_nonzero(ids == i) >= 9:
            yield ids == i


def rod_candidates(items):
    """Estimate a single horizontal rod from adjoining collinear colour regions."""
    from itertools import combinations
    from scipy.spatial.transform import Rotation
    candidates = []
    for a, b in combinations([s for s in items if 'longAxisXY' in s], 2):
        if a['color'] == b['color'] or abs(a['topZM'] - b['topZM']) > .005:
            continue
        d = np.subtract(b['xyM'], a['xyM'])
        distance = np.linalg.norm(d)
        if distance < .03:
            continue
        axis = (d if d[0] >= 0 else -d) / distance
        if any(abs(axis @ s['longAxisXY']) < .99 for s in (a,b)):
            continue
        widths = [min(s['visibleSpanXYM']) for s in (a,b)]
        if min(widths) < .8 * max(widths):
            continue
        lengths = [max(s['visibleSpanXYM']) for s in (a,b)]
        if abs(distance - sum(lengths)/2) > min(.012, .3*min(widths)):
            continue
        ends = np.array([a['xyM'],b['xyM']]) + np.outer([-lengths[0],lengths[1]],d/distance)/2
        length = np.linalg.norm(ends[1]-ends[0])
        if length < 3.5 * max(widths):
            continue
        yaw = np.arctan2(axis[1],axis[0])
        def orientation(tilt):
            rot = Rotation.from_euler('ZYX', [yaw, tilt, np.pi])
            return (np.roll(rot.as_quat(), 1).round(7) + 0.0).tolist()
        candidates.append(dict(colors=[a['color'],b['color']], xyM=ends.mean(0).round(4).tolist(),
             halfLengthM=round(length/2,4),widthM=round(np.mean(widths),4),
             topZM=round((a['topZM']+b['topZM'])/2,4),axisXY=axis.round(4).tolist(),
             graspDownQ=orientation(0),uprightQ=orientation(-np.pi/2),
             note='Estimated from aligned visible parts. Quaternions are TCP wxyz in base for a centre grasp.'))
    return candidates


def landmarks(frame, mount):
    """Project pixel centres onto the observed table and measure raised regions and flat pigment."""
    dep = frame['depth']
    h, w = dep.shape
    v,u = np.indices((h,w))
    f = .5*h / np.tan(np.deg2rad(frame['fovy'])*.5)
    rays = np.stack([np.ones_like(dep), (w/2-u-.5)/f, (h/2-v-.5)/f], axis=2)
    points = (rays*dep[...,None]) @ matrix_from_quat(mount['q']).T + mount['p']
    x,y,z = points.transpose(2,0,1)
    valid = (dep>.02)&(dep<1.8)&(x>.18)&(x<1.10)&(abs(y)<.55)
    support = z[valid & (abs(z)<.06)]
    if len(support)<100:
        return {'status':'table not measured'}
    hist, edges = np.histogram(support, bins=60, range=(-.06,.06))
    plane = edges[hist.argmax()]+.001
    if hist.max()<100:
        return {'status':'ambiguous table'}
    z0 = float(np.median(support[np.abs(support-plane)<.002]))
    dz = z-z0
    r,g,b = frame['rgb'].astype(float).transpose(2,0,1)
    red = (r>1.85*g)&(r>1.6*b)&(r>70)
    green = (g>1.3*b)&(g>1.3*r)&(g>50)
    blue = (b>1.4*r)&(b>1.15*g)&(b>65)
    neutral = ((np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b]))<24)&(g>100)
    items=[]
    for color, pigment in [('red',red), ('blue',blue), ('green',green), ('neutral',neutral)]:
        for mask in _visible_sets(valid & (dz>.005) & (dz<.26) & pigment):
            pts=points[mask]
            top = np.percentile(pts[:,2],96)
            bottom = np.min(pts[:,2])
            if color=='neutral' and top-z0>.085: continue
            xy = pts[:,:2]
            lo,hi=xy.min(0),xy.max(0)
            size=hi-lo
            if max(size)>.38 or min(size)<.008:continue
            centre=(hi+lo)/2
            cap=xy[pts[:,2]>top-.004]
            if len(cap)>=9 and np.all(np.ptp(cap,axis=0)>size*.62):
                centre=(cap.min(0)+cap.max(0))/2
            elif top-bottom > .02 and max(size)<.065:
                # Oblique views may see only the front of a round object.
                centre=xy[pts[:,2]>=np.percentile(pts[:,2],82)].mean(0)
            item=dict(color=color,xyM=centre.round(4).tolist(),topZM=round(top,4),
                      visibleSpanXYM=size.round(4).tolist(),pixels=int(mask.sum()))
            if max(size)>1.7*min(size):
                axis=np.linalg.eigh(np.cov(xy.T))[1][:,-1]
                if axis[0]<0:axis=-axis
                item['longAxisXY']=axis.round(3).tolist()
            items.append(item)
    # The table has a red component too. Require saturated pigment with similar green and blue.
    patches=[]
    for mask in _visible_sets(valid & (abs(dz)<.004) & red & (abs(g-b)<25)):
        xy=points[mask,:2]
        size=np.ptp(xy,axis=0)
        if .025<=min(size) and max(size)<.28:
            patches.append(dict(color='red',xyM=((xy.min(0)+xy.max(0))/2).round(4).tolist(),
                                visibleSpanXYM=size.round(4).tolist()))
    markings=[]
    for patch in sorted(patches,key=lambda r: -max(r['visibleSpanXYM'])):
        if not any(np.linalg.norm(np.subtract(patch['xyM'],x['xyM']))<.02 for x in markings):
            markings.append(patch)
    return dict(frame='base',tableZM=round(z0,4),raised=items,flatPigment=markings,rodCandidates=rod_candidates(items),
                note='Visible RGB-D estimates only. A top surface is not a grasp centre. Watch for occlusion.')


def install(runtime, calibration):
    """Extend RSI's named camera observation in the same snapshot, without reading task state."""
    sensors=json.loads(Path(calibration).read_text())['cameras']
    mount=next(c['mount'] for c in sensors if c['id']=='base_camera' and c['body']=='panda_link0')
    original=runtime.surface_landmarks
    def measure(frame, pose):
        result=original(frame,pose)
        if frame['camera']=='base_camera':
            result['tabletop']=landmarks(frame,mount)
        return result
    runtime.surface_landmarks=measure
