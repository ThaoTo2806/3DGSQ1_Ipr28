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
for name in("altitude","nodist","nors","centre","neither"):
    Q=Cam(name); X=Q.X[c].copy()
    for it in range(5):
        p,_=Q.proj(X[j],k); e=q-p; J=np.stack([(Q.proj(X[j]+1e-5*np.eye(3)[a],k)[0]-p)/1e-5 for a in range(3)],2); w=T*1.
        HH=np.zeros((len(c),3,3)); g=np.zeros((len(c),3)); np.add.at(HH,j,np.einsum("m,mai,maj->mij",w,J,J)); np.add.at(g,j,np.einsum("m,mai,ma->mi",w,J,e)); X+=np.linalg.solve(HH+1e-9*np.eye(3)*np.trace(HH,axis1=1,axis2=2)[:,None,None],g[...,None])[...,0]
    e=(q-Q.proj(X[j],k)[0])*1600/3840; v=~T; out[name]=np.array([(e[v&(gi[k]==i)]**2).sum(1).mean() for i in range(7)]); print(name,"delta^2 px at 1600",out[name].round(4),"rms all",round(float(np.sqrt((e[v]**2).sum(1).mean())),3),flush=True)
z=dict(np.load("pred.npz"))
for a in("nodist","nors"):
    print(a,"edge energy implied by the measurement, E|grad|^2 =2*dMSE/delta^2",(2*z["M_"+a]/out[a]).round(5))
np.savez("pred2.npz",**out)
