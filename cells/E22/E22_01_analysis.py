# E22.01 analysis, fixed before the run. Usage: python v22.py <folder with the 4 result ZIPs>   (or "test" for a known answer)
import sys,io,zipfile,numpy as np,pandas as pd
SETS,M=["both","no_distortion","no_shutter","neither"],["PSNR","PSNR_fit","SSIM","LPIPS"]; T={}
if sys.argv[1]=="test":
    rng=np.random.default_rng(0); b=rng.normal(30,2,75); ix=[(g,i) for g,n in zip(["55m","110m","160m","200m","257m","350m","450m"],[14,14,13,10,10,10,4]) for i in range(n)]
    for s in SETS:
        for c in("colour","plain"):
            d,r,e=s in("no_distortion","neither"),s in("no_shutter","neither"),c=="plain"
            for k in(0,1): x=b-.4*d-.4*r-2*e-.3*(d and r)+rng.normal(0,.05,75); T[s,c,k]=pd.DataFrame({m:x for m in M},index=pd.MultiIndex.from_tuples(ix,names=["group","frame"]))
else:
    for p in(1,2,3,4):
        z=zipfile.ZipFile(f"{sys.argv[1]}/4px_zeit_E22_01_part{p}_results.zip")
        for c in("colour","plain"):
            for k in(0,1):
                d=pd.read_csv(io.BytesIO(z.read(f"{SETS[p-1]}_{c}_s{k}_per_view.csv"))); d=d[d.split=="val"].set_index(["group","frame"]).sort_index(); assert len(d)==75; T[SETS[p-1],c,k]=d
ref=T["both","colour",0].index; assert all((t.index==ref).all() for t in T.values()); g=ref.get_level_values(0); bl=[]
for h in pd.unique(g): i=np.flatnonzero(g==h); bl+=[i[j:j+10] for j in range(0,len(i),10)]
rng=np.random.default_rng(0); pk=rng.integers(0,len(bl),(20000,len(bl))); n=np.array([len(b) for b in bl])
def ci(x): s=np.array([x[b].sum() for b in bl]); return np.quantile(s[pk].sum(1)/n[pk].sum(1),[.05/7/2,1-.05/7/2])
print(len(bl),"blocks")
for m in M:
    sg=-1 if m=="LPIPS" else 1; L=lambda s,c,k:sg*(T["both","colour",k][m]-T[s,c,k][m]).to_numpy()
    def eff(k):
        D,S_,E,DS=L("no_distortion","colour",k),L("no_shutter","colour",k),L("both","plain",k),L("neither","colour",k); DE,SE,A=L("no_distortion","plain",k),L("no_shutter","plain",k),L("neither","plain",k)
        return {"distortion":D,"shutter":S_,"colour":E,"distortion x shutter":DS-D-S_,"distortion x colour":DE-D-E,"shutter x colour":SE-S_-E,"triple":A-DS-DE-SE+D+S_+E,"(all three ignored)":A}
    a,b=eff(0),eff(1); print("\n"+m)
    for q in a:
        x=(a[q]+b[q])/2; lo,hi=ci(x); s0,s1=a[q].mean(),b[q].mean(); v=""
        if m=="PSNR" and q[0]!="(": v=("COUNTS" if x.mean()>=.3 and lo>0 and min(s0,s1)>0 else "does not count") if " x " not in q and q!="triple" else ("REAL" if (lo>0 or hi<0) and s0*s1>0 else "not found")
        print(f"  {q:22s} {x.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  seeds {s0:+.4f} {s1:+.4f}  {v}")
