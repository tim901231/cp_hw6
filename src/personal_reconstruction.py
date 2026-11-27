"""Reconstruct the two personal shadow sweeps with and without denoising."""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from bonu3 import dual_reference_plane, estimate_dual_planes, intersect_rays
from cp_hw6 import pixel2ray
from main import four_point_geometry, save_shadow_calibration

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'output' / 'personal'
# (x, y) outlines traced against the first frame. The beige cast shadows are excluded.
OUTLINES = {
    'obj1': [(681,586),(698,570),(749,571),(827,585),(842,576),(856,585),(862,615),(891,620),
             (920,625),(942,653),(960,687),(980,722),(1005,758),(1047,784),(1064,808),(1065,828),
             (1049,853),(1011,872),(936,884),(882,881),(830,870),(784,850),(729,828),(691,814),
             (666,790),(650,755),(669,720),(675,661),(685,620)],
    'obj2': [(697,858),(704,835),(735,811),(750,806),(757,777),(774,737),(796,705),(828,674),
             (854,655),(883,643),(899,637),(923,640),(957,652),(994,666),(1034,675),(1064,694),
             (1087,726),(1098,754),(1089,783),(1062,820),(1038,847),(1000,864),(981,894),(951,914),
             (900,928),(853,936),(790,934),(746,920),(713,900),(697,880)],
}

def load_roi(paths, bounds, denoise):
    y0,x0,y1,x1 = bounds
    frames = []
    for path in paths:
        frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)[y0:y1,x0:x1]
        if denoise:
            frame = cv2.bilateralFilter(frame, 5, 17, 2.0)
        frames.append(frame)
    stack = np.stack(frames)
    if denoise:
        for i in range(1,len(stack)-1):
            # Keep the originals as neighbors for each window.
            window = [previous, stack[i], stack[i+1]] if i > 1 else stack[:3]
            filtered = np.median(window,axis=0)
            previous = stack[i].copy()
            stack[i] = filtered
    return stack

def references(frames, object_roi=False):
    lit = frames[:16].mean(axis=0) if object_roi else np.percentile(frames, 78, axis=0)
    dark = np.partition(frames, 2, axis=0)[:3].mean(axis=0)
    amplitude = lit - dark
    midpoint = (lit + dark) / 2
    return frames.astype(np.float32) - midpoint.astype(np.float32), amplitude

def robust_edges(paths, bounds, mtx, dist, denoise):
    y0, x0, _, _ = bounds
    frames, amplitude = references(load_roi(paths,bounds,denoise))
    h,w = amplitude.shape
    ys = np.arange(h)
    lines = np.full((len(frames),3),np.nan)
    pixel_lines = lines.copy()
    for i, frame in enumerate(frames):
        # Find positive-going crossings with a clear dark-to-light gradient.
        jump = frame[:,16:]-frame[:,:-16]
        crossings = (frame[:,8:-8] <= 0)&(frame[:,9:-7]>0)&(amplitude[:,8:-8]>18)
        scores = np.where(crossings,jump,-np.inf)
        candidates = scores.argmax(axis=1)
        good = scores[ys,candidates] > 8
        y = ys[good]
        x = candidates[good]+8
        if len(y) < max(12,h//4):
            continue
        before, after = frame[y,x],frame[y,x+1]
        x = x - before/(after-before)
        xy = np.column_stack((x+x0,y+y0))
        vx,vy,cx,cy = cv2.fitLine(xy.astype('float32'),cv2.DIST_WELSCH,0,0.01,0.01).ravel()
        inlier = np.abs((xy[:,0]-cx)*vy-(xy[:,1]-cy)*vx) < 5
        xy = xy[inlier]
        if len(xy)<max(12,h//4) or np.ptp(xy[:,1]) < .55*h:
            continue
        pixel_lines[i] = np.linalg.svd(np.column_stack((xy,np.ones(len(xy)))),full_matrices=False)[2][-1]
        rays = pixel2ray(xy,mtx,dist).squeeze(1)
        lines[i] = np.linalg.svd(rays,full_matrices=False)[2][-1]
    return lines, pixel_lines

def stable_frames(wall,floor):
    # Both edge positions should follow each sweep smoothly near the ROI mid-row.
    ok = np.isfinite(wall[:,0])&np.isfinite(floor[:,0])
    for line,y in ((wall,250),(floor,964)):
        x = -(line[:,1]*y+line[:,2])/line[:,0]
        for i in np.flatnonzero(ok):
            patch=x[max(0,i-3):i+4]
            local=patch[np.isfinite(patch)]
            if len(local)<3 or abs(x[i]-np.median(local))>24:
                ok[i]=False
    return ok

def geometry_at_crossing(times, rays, wall_roi, floor_roi, paths, mtx, dist, poses, denoise):
    wl, wp = robust_edges(paths,wall_roi,mtx,dist,denoise)
    fl, fp = robust_edges(paths,floor_roi,mtx,dist,denoise)
    good = stable_frames(wp,fp)
    wl[~good] = fl[~good] = wp[~good] = fp[~good] = np.nan
    tvec_h, rmat_h = poses[0]
    tvec_v, rmat_v = poses[1]
    normal, offset, samples = four_point_geometry(
        wp, fp, mtx, dist, tvec_h, rmat_h, tvec_v, rmat_v,
        (120, 420), (floor_roi[0] + 6, floor_roi[2] - 6),
    )
    dual = estimate_dual_planes(fl,wl,*(dual_reference_plane(*p) for p in poses))
    # Interpolate only across short gaps between well-supported fits.
    valid=np.flatnonzero(good & np.isfinite(dual).all(axis=1))
    if len(valid) < 2:
        raise ValueError("The sweep has fewer than two supported shadow planes")
    lo=np.searchsorted(valid,times,side='right')-1
    hi=lo+1
    li=valid[np.clip(lo,0,len(valid)-1)]
    ri=valid[np.clip(hi,0,len(valid)-1)]
    weight=np.divide(times-li,ri-li,out=np.zeros_like(times),where=ri>li)
    on_sweep=(lo>=0)&(hi<len(valid))&(ri-li<=3)
    def lerp(values):
        return (1-weight[:,None])*values[li]+weight[:,None]*values[ri]
    baseline=intersect_rays(rays,lerp(normal),lerp(offset[:,None])[:,0])
    omega=lerp(dual)
    norm=np.linalg.norm(omega,axis=1)
    dual_points=intersect_rays(rays,omega/norm[:,None],1/norm)
    baseline[~on_sweep]=dual_points[~on_sweep]=np.nan
    return baseline, dual_points, valid, (samples, normal, offset)

def crossings(paths,bounds,mask,denoise):
    stack=load_roi(paths,bounds,denoise)
    noise=stack[:16].std(axis=0)
    delta,amp=references(stack,object_roi=True)
    # Require a substantial drop for two consecutive frames, then interpolate
    # the preceding midpoint crossing so the timing matches the fitted edge.
    minimum=np.maximum(9,5.0*noise)
    dark=delta<-np.maximum(1.5,amp*.15)
    persistent=dark[:-1]&dark[1:]
    first=persistent.argmax(axis=0)
    last=np.full(mask.shape,-1,dtype=int)
    for t,frame in enumerate(delta):
        last[(t<first)&(frame>0)]=t
    y,x=np.where(mask&(last>=0)&(amp>=minimum))
    t=last[y,x]
    positive=delta[t,y,x]
    negative=delta[t+1,y,x]
    xy=np.column_stack((x+bounds[1],y+bounds[0]))
    return xy,t+positive/(positive-negative),np.median(noise[mask])

def depth_image(points, pixels, bounds):
    y0,x0,y1,x1=bounds
    z=np.full((y1-y0,x1-x0),np.nan)
    z[pixels[:,1]-y0,pixels[:,0]-x0]=points[:,2]
    return z

def height(points,pose):
    t,r=pose
    return np.sum((points-t.ravel())*r[:,2],axis=1)

def run(name):
    directory = ROOT / "data" / name
    paths = sorted(directory.glob("[0-9]" * 6 + ".jpg"))
    if len(paths) < 16 or [int(p.stem) for p in paths] != list(range(1, len(paths) + 1)):
        raise ValueError(f"{directory}: expected a consecutive sweep starting with 000001.jpg")
    poses=[]
    with np.load(ROOT/'data'/name/'extrinsic_calib.npz') as p:
        for k in ('h','v'):
            poses.append((p[f'tvec_{k}'],p[f'rmat_{k}']))
    with np.load(ROOT/'data/my_calib/intrinsic_calib.npz') as p:
        mtx,dist=p['mtx'],p['dist']
    poly=np.array(OUTLINES[name])
    x0,y0=poly.min(axis=0)-20
    x1,y1=poly.max(axis=0)+21
    bounds=y0,x0,y1,x1
    mask=np.zeros((y1-y0,x1-x0),np.uint8)
    cv2.fillPoly(mask,[poly-[x0,y0]],1)
    mask=mask.astype(bool)
    wall=(64,240,480,1610)
    floor=(908,422,974,1270) if name=='obj1' else (943,422,980,1270)
    lit=cv2.cvtColor(cv2.imread(str(paths[0])),cv2.COLOR_BGR2RGB)
    results=[]
    for denoise in (False,True):
        xy,times,noise=crossings(paths,bounds,mask,denoise)
        rays=pixel2ray(xy.astype('float64'),mtx,dist).squeeze(1)
        baseline, dual, valid, geometry = geometry_at_crossing(
            times, rays, wall, floor, paths, mtx, dist, poses, denoise
        )
        finite=np.isfinite(dual[:,2])
        if not finite.any():
            raise ValueError(f"{name}: no valid forward intersections")
        heights=height(dual[finite],poses[0])
        shared=finite & np.isfinite(baseline[:,2])
        print(name,denoise,'noise',round(noise,2),'support',len(valid),valid[0]+1,valid[-1]+1,
              'cloud',finite.sum(),mask.sum(),'Z',np.percentile(dual[finite,2],[2,50,98]).round(1),
              'H',np.percentile(heights,[1,10,50,90,99]).round(1),
              'method diff',np.percentile(np.abs(dual[shared,2]-baseline[shared,2]),[50,95]).round(1),
              'time',np.percentile(times[finite],[0,50,100]).round(1),flush=True)
        results.append((xy, times, baseline, dual, valid, geometry))
    return results,mask,bounds,lit,poses,paths

def export(name, output):
    results,mask,bounds,lit,poses,paths=run(name)
    y0,x0,y1,x1=bounds
    floor_t,floor_r=poses[0]
    extent=(x0,x1,y1,y0)
    fig=plt.figure(figsize=(13.4,8.2),layout='constrained')
    fig.get_layout_engine().set(rect=(0,.03,1,.97))
    fig.suptitle(f'{name} · {"Boot" if name=="obj1" else "Cap"}')
    ax=fig.add_subplot(2,3,1)
    ax.imshow(lit[y0:y1,x0:x1],extent=extent)
    ax.contour(np.arange(x0,x1)+.5,np.arange(y0,y1)+.5,mask,levels=[.5],colors='#e2d57c',linewidths=.8)
    ax.set_title('Input and object outline')
    ax.set_axis_off()
    clean=[]
    for i, (xy, _, _, dual, _, _) in enumerate(results):
        good = np.isfinite(dual[:,2]) & (height(dual,poses[0])>=-15)
        clean.append(good)
        print(name,i,'visible (above −15 mm)',int(good.sum()),'adjacent depth roughness median/p90',flush=True)
        zr=depth_image(np.where(good[:,None],dual,np.nan),xy,bounds)
        jumps=np.abs(np.r_[np.diff(zr,axis=0).ravel(),np.diff(zr,axis=1).ravel()])
        print(np.nanpercentile(jumps,[50,90,95]).round(2),flush=True)

    xy, t, baseline, dual, valid, geometry = results[-1]
    lo,hi=np.nanpercentile(dual[clean[-1],2],[1,99])
    for panel,(index,method) in enumerate(((0,'dual'),(1,'dual'),(1,'four-point')),start=2):
        pix, _, base, dp, _, _ = results[index]
        cloud=dp if method=='dual' else base
        good=np.isfinite(cloud[:,2])&(height(cloud,poses[0])>=-15)
        zr=depth_image(np.where(good[:,None],cloud,np.nan),pix,bounds)
        ax=fig.add_subplot(2,3,panel)
        ax.set_facecolor('#e9e9e9')
        im=ax.imshow(zr,extent=extent,cmap='viridis_r',vmin=lo,vmax=hi,interpolation='nearest')
        title = {'dual': 'Dual space', 'four-point': 'Four-point'}[method]
        ax.set_title(f'{title} · {"denoised" if index else "unfiltered"}')
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im,ax=ax,shrink=.64,label='Camera Z (mm)')

    accepted=clean[-1]
    localized=dual[accepted]-floor_t.ravel()
    world=np.sum(localized[:,:,None]*floor_r[None,:,:],axis=1)
    reference=np.mean([cv2.imread(str(p))[y0:y1,x0:x1,::-1] for p in paths[:16]],axis=0)
    rgb=np.rint(reference[xy[accepted,1]-y0,xy[accepted,0]-x0]).astype(np.uint8)
    origin=np.median(world,axis=0)
    origin[2] = 0
    world=world-origin
    low,high=np.percentile(world,[1,99],axis=0)
    low[2]=min(low[2],0)
    shown=np.all((world>=low)&(world<=high),axis=1)
    for index,(elev,azim,label) in enumerate([(29,-101,'Camera-facing view'),(22,-29,'Oblique view')],start=5):
        ax=fig.add_subplot(2,3,index,projection='3d')
        idx=np.flatnonzero(shown)[::2]
        ax.scatter(*world[idx].T,c=rgb[idx]/255,s=.8,depthshade=False)
        ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),zlim=(low[2],high[2]),
               xlabel='Across (mm)',ylabel='Along floor (mm)',zlabel='Height (mm)',
               title=label)
        ax.set_box_aspect(high-low)
        ax.view_init(elev=elev,azim=azim)
    output.mkdir(parents=True, exist_ok=True)
    save_shadow_calibration(output / name, np.arange(1, len(paths) + 1), *geometry)
    fig.text(.5,.008,'Gray: missing depth or below the floor tolerance. 3D views trim the outer coordinate percentiles for display.',
             ha='center',fontsize=9,color='#444444')
    fig.savefig(output/f'{name}_reconstruction.png',dpi=150)
    plt.close(fig)
    np.savez_compressed(output/f'{name}_point_cloud.npz', points_camera_mm=dual[accepted],
                        rgb=rgb, pixels_xy=xy[accepted], shadow_frame=t[accepted]+1,
                        four_point_camera_mm=baseline[accepted], height_mm=height(dual[accepted],poses[0]),
                        valid_plane_frames=valid+1)
    print(name,'filtered range',np.percentile(dual[accepted,2],[5,50,95]).round(1),
          'below -15', int(np.isfinite(dual[:,2]).sum()-accepted.sum()),flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", nargs="+", choices=tuple(OUTLINES), default=tuple(OUTLINES))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    for name in args.sequence:
        export(name, args.output)


if __name__ == "__main__":
    main()
