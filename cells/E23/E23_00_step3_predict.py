import numpy as np,zipfile,io
from PIL import Image
G=["55m","110m","160m","200m","257m","350m","450m"]; z=dict(np.load("pred.npz")); o=dict(np.load("pred2.npz"))
Z=zipfile.ZipFile("D:/HOCTAP/abc/3DGSQ1_Ipr28/cells/4px_zeit_E20_01_part1_results.zip"); E=[]
for g in G:
    a=np.asarray(Image.open(io.BytesIO(Z.read(f"full_s0_{g}.jpg"))).convert("RGB"),float)/255; gx=(a[:,2:]-a[:,:-2])/2; gy=(a[2:]-a[:-2])/2; E.append(.5*((gx**2).mean()+(gy**2).mean())*2)
E=np.array(E); print("edge energy E|grad|^2 (one render per altitude)",E.round(5))
n=np.array([14,14,13,10,10,10,4]); w=n/n.sum(); db=lambda m:10*np.log10(1+m/z["base"])
rows=[]
for a in("centre","nors","nodist","neither"):
    p=db(.5*o[a]*E); line=f"{a:8s} predicted {p@w:.2f} dB "+str(p.round(2))
    if "M_"+a in z: m=db(z["M_"+a]); line+=f" | measured {m@w:.2f} "+str(m.round(2)); rows+=list(zip(p,m))
    print(line)
r=np.array(rows); rk=lambda x:x.argsort().argsort(); print("21 pairs: rank correlation %.2f, median measured/predicted %.2f"%(np.corrcoef(rk(r[:,0]),rk(r[:,1]))[0,1],np.median(r[7:,1]/r[7:,0])))
for nm,s in(("shutter",slice(7,14)),("distortion",slice(14,21))): print(nm,"rank correlation inside the effect %.2f"%np.corrcoef(rk(r[s,0]),rk(r[s,1]))[0,1])
