# Known answer first: camera "full" makes the observations; each simpler camera refits every 3D point to ALL training views; what is left on validation views is the shift delta.
import numpy as np,pandas as pd
P=pd.read_csv("poses.csv"); P["frame"]=P.image.str.extract(r"_(\d+)\.")[0].astype(int); GN=["55m","110m","160m","200m","257m","350m","450m"]; gi=P.group.map(GN.index).to_numpy(); tr=(P.split=="train").to_numpy(); n=594
fr={(g,a):i for i,(g,a) in enumerate(zip(P.group,P.frame))}; nb=[(fr.get((g,a-1),i),fr.get((g,a+1),i)) for i,(g,a) in enumerate(zip(P.group,P.frame))]; A,B=np.array(nb).T; dt=(P.frame.to_numpy()[B]-P.frame.to_numpy()[A]).astype(float); dt[dt<=0]=1
class Cam:
    def __init__(s,name,tau=None):
        z=np.load(f"sfm/c3_F_{name}.npz"); s.R,s.C,s.L=z["R"],z["C"],z["lens"]; s.t=float(z["tau"][0]); s.X=z["X"]
        R,C=s.R,s.C; s.V=np.einsum("nij,nj->ni",R,(C[B]-C[A])/dt[:,None]); D=np.einsum("nij,nkj->nik",R[B],R[A]); s.om=np.stack([D[:,2,1]-D[:,1,2],D[:,0,2]-D[:,2,0],D[:,1,0]-D[:,0,1]],1)/2/dt[:,None]
    def proj(s,X,k):                     # X (m,3), views k (m)
        Xc=np.einsum("mij,mj->mi",s.R[k],X-s.C[k]); D=np.cross(s.om[k],Xc)-s.V[k]; L=s.L[gi[k]].T; row=0.
        for _ in range(1 if s.t==0 else 4):
            Y=Xc+D*(s.t*row)[:,None] if np.ndim(row) else Xc; a,b=Y[:,0]/Y[:,2],Y[:,1]/Y[:,2]; r=a*a+b*b; d=1+L[3]*r+L[4]*r*r
            p=np.stack([L[0]*(a*d+2*L[5]*a*b+L[6]*(r+2*a*a))+L[1],L[0]*(b*d+L[5]*(r+2*b*b)+2*L[6]*a*b)+L[2]],1); row=np.clip(p[:,1]/2160-.5,-.6,.6)
        return p,Y[:,2]
F=Cam("altitude"); c=np.random.default_rng(0).choice(len(F.X),1200,replace=False)
def obs(cam,X,m=None):
    k=np.tile(np.arange(n),len(X)); j=np.repeat(np.arange(len(X)),n); p,d=cam.proj(X[j],k); return k,j,p,d
k,j,q,d=obs(F,F.X[c]); s=(d>.2)&(abs(q[:,0]-1920)<1920)&(abs(q[:,1]-1080)<1080); k,j,q=k[s],j[s],q[s]; T=tr[k]; print("observations",len(k))
out={}
import sys
for name in [sys.argv[1]]:
    Q=Cam(name); X=Q.X[c].copy()
    for it in range(4):
        p,_=Q.proj(X[j],k); e=q-p; J=np.stack([(Q.proj(X[j]+1e-5*np.eye(3)[a],k)[0]-p)/1e-5 for a in range(3)],2); w=T*1.
        HH=np.zeros((len(c),3,3)); g=np.zeros((len(c),3)); np.add.at(HH,j,np.einsum("m,mai,maj->mij",w,J,J)); np.add.at(g,j,np.einsum("m,mai,ma->mi",w,J,e)); X+=np.linalg.solve(HH+1e-9*np.eye(3)*np.trace(HH,axis1=1,axis2=2)[:,None,None],g[...,None])[...,0]
    e=(q-Q.proj(X[j],k)[0])*1600/3840; v=~T; out[name]=np.array([(e[v&(gi[k]==i)]**2).sum(1).mean() for i in range(7)]); print(name,"delta^2 px at 1600",out[name].round(4),"rms all",round(float(np.sqrt((e[v]**2).sum(1).mean())),3),flush=True)

import zipfile,io
from PIL import Image
Z=zipfile.ZipFile("D:/HOCTAP/abc/3DGSQ1_Ipr28/cells/4px_zeit_E20_01_part1_results.zip"); base=np.load("pred.npz")["base"]; iso=[];ani=[];loc=[];sh=[]
def B(x,y): x=x/960-1; y=y/540-1; return np.stack([x**a*y**b for a in range(5) for b in range(5-a)],1)
for i,g in enumerate(GN):
    a=np.asarray(Image.open(io.BytesIO(Z.read(f"full_s0_{g}.jpg"))).convert("RGB"),float)/255; gx=((a[1:-1,2:]-a[1:-1,:-2])/2); gy=((a[2:,1:-1]-a[:-2,1:-1])/2); Ex,Ey=(gx**2).mean(),(gy**2).mean(); Exy=(gx*gy).mean(2); gx2,gy2=(gx**2).mean(2),(gy**2).mean(2)
    V=[x for x in np.unique(k[v&(gi[k]==i)])]; yy,xx=np.mgrid[2:898:6,2:1598:6]; l=[];dx=[];dy=[]
    for f in V:
        m=k==f; u=q[m]*1600/3840; c_,*_=np.linalg.lstsq(B(u[:,0]*1.2,u[:,1]*1.2),e[m],rcond=None); D=B(xx.ravel()*1.2,yy.ravel()*1.2)@c_; lim=np.abs(e[m]).max(0); D=np.clip(D,-lim,lim); iy,ix=yy.ravel()-1,xx.ravel()-1
        l.append((D[:,0]**2*gx2[iy,ix]+D[:,1]**2*gy2[iy,ix]+2*D[:,0]*D[:,1]*Exy[iy,ix]).mean())
    m=v&(gi[k]==i); dx2,dy2=(e[m]**2).mean(0); sh.append((dx2/(dx2+dy2),Ex/(Ex+Ey))); iso.append(.5*(dx2+dy2)*(Ex+Ey)); ani.append(dx2*Ex+dy2*Ey); loc.append(np.mean(l))
w=np.array([14,14,13,10,10,10,4])/75; dB=lambda x:(lambda p:f"{p@w:.2f} {p.round(2)}")(10*np.log10(1+np.array(x)/base))
print("share of shift that is horizontal / of edge energy",np.round(sh,2).T.tolist()); print(" isotropic",dB(iso)); print(" by direction",dB(ani)); print(" by direction and place",dB(loc))
