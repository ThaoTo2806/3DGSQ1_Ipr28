import numpy as np,pandas as pd,zipfile,io
from PIL import Image
Z=[zipfile.ZipFile(f"D:/HOCTAP/abc/3DGSQ1_Ipr28/cells/4px_zeit_E20_01_part{p}_results.zip") for p in(1,2,3)]
def rd(n):
    for z in Z:
        if n in z.namelist(): return io.BytesIO(z.read(n))
G=["55m","110m","160m","200m","257m","350m","450m"]; P=pd.read_csv("poses.csv"); gi=P.group.map(G.index).to_numpy()
pv=lambda a:(lambda d:d[d.split=="val"].set_index(["group","frame"]).sort_index())(pd.read_csv(rd(a+"_s0_per_view.csv")))
full=pv("full"); print(list(full.columns)); im=Image.open(rd("full_s0_110m.jpg")); print("panel",im.size); im.resize((im.width//2,im.height//2)).save("panel110.png")
e={n:np.load(f"sfm/c3_F_{n}.npz")["eh"] for n in("altitude","nodist","nors","centre","neither")}; gk=gi[np.load("sfm/c3_F_altitude.npz")["kh"]]
cut=5; ok=np.all([v<cut for v in e.values()],0); S=(1600/3840)**2
D={n:np.array([((e[n]**2-e["altitude"]**2)[ok&(gk==i)]).mean()*S for i in range(7)]) for n in e if n!="altitude"}
for n in D: print(n,"added squared shift at 1600 px",D[n].round(4))
M={}
for a,n in(("no_distortion","nodist"),("no_shutter","nors"),("centre_sfm","centre")):
    b=pv(a); M[n]=(10**(-b.PSNR/10)-10**(-full.PSNR/10)).groupby("group").mean().reindex(G).to_numpy(); dB=(full.PSNR-b.PSNR).groupby("group").mean().reindex(G).to_numpy()
    print(n,"measured dB",dB.round(2),"added MSE e-5",(M[n]*1e5).round(2))
np.savez("pred.npz",**{f"D_{k}":v for k,v in D.items()},**{f"M_{k}":v for k,v in M.items()},base=(10**(-full.PSNR/10)).groupby("group").mean().reindex(G).to_numpy())
