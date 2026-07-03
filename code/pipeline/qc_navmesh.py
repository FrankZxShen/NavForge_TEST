# Step 4 quality checks (no UE): furniture-clipping (out of room), nav-point spill, geometry anomalies.
import sys, os, numpy as np
OUT=os.environ.get("NAVFORGE_OUT", "out")
tag=sys.argv[1]
def load_geom(tag):
    rows=[]
    with open(f"{OUT}/geom_{tag}.csv") as f:
        next(f)
        for l in f:
            p=l.strip().split(",")
            if len(p)<8: continue
            rows.append((p[0],float(p[1]),-float(p[2]),float(p[3]),float(p[4]),float(p[5]),float(p[6]),p[7]))  # Y-flip
    return rows
rows=load_geom(tag)
floors=[r for r in rows if r[0]=="floor"]
furns =[r for r in rows if r[0]=="furniture"]
nav_csv=f"{OUT}/nav_points_{tag}_dense.csv"
if not os.path.exists(nav_csv):
    nav_csv=f"{OUT}/nav_points_{tag}_walls.csv"
pts=np.loadtxt(nav_csv,delimiter=",",skiprows=1)

def rect(r): _,cx,cy,cz,dx,dy,dz,nm=r; return (cx-dx/2,cy-dy/2,cx+dx/2,cy+dy/2)
def overlap_frac(fr, rlist):
    # fraction of furniture footprint area covered by union of floor rects (grid approx)
    fx0,fy0,fx1,fy1=fr
    xs=np.linspace(fx0,fx1,11); ys=np.linspace(fy0,fy1,11)
    inside=0; tot=0
    for x in xs:
        for y in ys:
            tot+=1
            if any(rx0<=x<=rx1 and ry0<=y<=ry1 for rx0,ry0,rx1,ry1 in rlist): inside+=1
    return inside/tot
frects=[rect(r) for r in floors]
print(f"===== QC {tag}: {len(furns)} furniture, {len(floors)} floors =====")
clip=[]
for r in furns:
    fr=rect(r); frac=overlap_frac(fr,frects)
    if frac<0.5:  # >50% of furniture footprint outside any room floor
        clip.append((r[7],frac,r[1],r[2],r[4],r[5]))
clip.sort(key=lambda x:x[1])
print(f"[穿模/出界] furniture with <50% footprint inside a room floor: {len(clip)}/{len(furns)}")
for nm,frac,cx,cy,dx,dy in clip[:15]:
    print(f"   {frac*100:4.0f}% inside | {nm[:34]:34s} c=({cx:.0f},{cy:.0f}) size=({dx:.0f}x{dy:.0f})cm")
# nav point spill: fraction outside floor rects
def inside_floor(px,py): return any(rx0<=px<=rx1 and ry0<=py<=ry1 for rx0,ry0,rx1,ry1 in frects)
spill=sum(not inside_floor(px,py) for px,py in pts[:,:2])
print(f"[nav 溢出] points outside room floors: {spill}/{len(pts)} ({100*spill/len(pts):.0f}%)")
# z anomalies among drawn classes
zc=[r[3] for r in rows if r[0] in ('floor','wall','furniture')]
zc=np.array(zc)
print(f"[z 异常] floor/wall/furniture cz range: [{zc.min():.0f},{zc.max():.0f}]cm; |cz|>1000cm outliers: {(np.abs(zc)>1000).sum()}")
