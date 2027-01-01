# Bundle adjustment with a moving camera: 594 poses, lens, readout time(s), points eliminated by Schur complement. Pixels of 3840 x 2160.
import sys,time,numpy as np,pandas as pd,scipy.sparse as sp
import os; PICK,LENSM,OUTN=os.environ['PICK'],os.environ['LENSM'],os.environ['OUTN']; S,mode=sys.argv[1],sys.argv[2]; NP=int(sys.argv[3]) if len(sys.argv)>3 else 60000; sim=float(sys.argv[4]) if len(sys.argv)>4 else None; t0=time.time(); rng=np.random.default_rng(1)
P=pd.read_csv(S+"/poses.csv"); P["frame"]=P.image.str.extract(r"_(\d+)\.")[0].astype(int); G=P.group.to_numpy(); GN=["55m","110m","160m","200m","257m","350m","450m"]; gi=np.array([GN.index(g) for g in G]); n=len(P)
q=P[["qw","qx","qy","qz"]].to_numpy(float); q/=np.linalg.norm(q,axis=1,keepdims=True); w,x,y,z=q.T
R=np.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],1).reshape(-1,3,3); T=P[["tx","ty","tz"]].to_numpy(float); C=-np.einsum("nji,nj->ni",R,T)
o=np.load(S+"/sfm/obs.npz"); pt=np.load(S+"/sfm/pts.npz"); k,xy,pid=o["k"].astype(int),o["xy"].astype(float),o["pid"]
s=np.argsort(pt["pid"]); ppid,PX=pt["pid"][s],pt["X"][s]; j=np.searchsorted(ppid,pid); cnt=np.bincount(j,minlength=len(ppid))
# keep points with long tracks, balanced: at least 5 views; sample NP of them

HALF=int(os.environ.get("HALF","0")); na=np.zeros((len(ppid),7),np.int32); np.add.at(na,(j,gi[k]),1); q_=(cnt>=5)&((ppid%2==HALF)|(HALF<0)); two=(na>0).sum(1)>1
if PICK=="random": c=rng.choice(np.flatnonzero(q_),NP,replace=False)
elif PICK=="cross": c=np.flatnonzero(q_&two); c=rng.choice(c,min(NP,len(c)),replace=False)
else:    # every pair of altitudes gets the same share as far as points exist; half of the sample stays random
    B_=(na>0).astype(np.int32); c=[rng.choice(np.flatnonzero(q_),NP//2,replace=False)]
    pairs=[(a_,b_) for a_ in range(7) for b_ in range(a_)]
    for a_,b_ in pairs: z_=np.flatnonzero(q_&(B_[:,a_]*B_[:,b_]>0)); c.append(rng.choice(z_,min(len(z_),NP//2//21),replace=False))
    c=np.unique(np.concatenate(c))
new=np.full(len(ppid),-1); new[c]=np.arange(len(c)); m=new[j]>=0; k,xy,j=k[m],xy[m],new[j[m]]; X=PX[c].copy(); M=len(X)
W,H=3840,2160; f,cx,cy=.8536903*W,1926.898896,1083.052555
fr={(g,a):i for i,(g,a) in enumerate(zip(G,P.frame))}; nb=[(fr.get((g,a-1),i),fr.get((g,a+1),i)) for i,(g,a) in enumerate(zip(G,P.frame))]; A,B=np.array(nb).T; dt=(P.frame.to_numpy()[B]-P.frame.to_numpy()[A]).astype(float); ok=dt>0; dt[~ok]=1
def vel(R,C):
    V=np.einsum("nij,nj->ni",R,(C[B]-C[A])/dt[:,None]); D=np.einsum("nij,nkj->nik",R[B],R[A]); om=np.stack([D[:,2,1]-D[:,1,2],D[:,0,2]-D[:,2,0],D[:,1,0]-D[:,0,1]],1)/2/dt[:,None]; return V,om
def exp(r):
    a=np.linalg.norm(r,axis=1)+1e-300; u=r/a[:,None]; K=np.zeros((len(r),3,3)); K[:,0,1],K[:,0,2],K[:,1,0],K[:,1,2],K[:,2,0],K[:,2,1]=-u[:,2],u[:,1],u[:,2],-u[:,0],-u[:,1],u[:,0]; return np.eye(3)+np.sin(a)[:,None,None]*K+(1-np.cos(a))[:,None,None]*K@K
nl=7 if LENSM=='each' else 1; lens=np.tile(np.array([f,cx,cy,.0067,0,0,0]),(nl,1)); ng=7 if mode=="each" else 1; tau=np.full(ng,float(os.environ.get("FIXT","0")))
def project(Xc,L):
    L=np.atleast_2d(L).T; a,b=Xc[:,0]/Xc[:,2],Xc[:,1]/Xc[:,2]; r=a*a+b*b; d=1+L[3]*r+L[4]*r*r; return np.stack([L[0]*(a*d+2*L[5]*a*b+L[6]*(r+2*a*a))+L[1],L[0]*(b*d+L[5]*(r+2*b*b)+2*L[6]*a*b)+L[2]],1)
def model(R,C,X,L,tau,k,j,row,vo=None):
    V,om=vo if vo else vel(R,C); Xc=np.einsum("nij,nj->ni",R[k],X[j]-C[k]); D=np.cross(om[k],Xc)-V[k]; t=tau[gi[k]] if len(tau)==7 else tau[0]; return project(Xc+D*(t*row)[:,None],L[gi[k]] if len(L)==7 else L),Xc,D,t
rowof=lambda xy: (xy[:,0]/W-.5)*W/H if mode=="cols" else xy[:,1]/H-.5
if sim is not None:     # known answer: same geometry, synthetic observations
    row0=xy[:,1]/H-.5; p,_,_,_=model(R,C,X,lens,np.array([0.]),k,j,row0)
    for _ in range(4): p,*_=model(R,C,X,lens,np.array([sim]),k,j,p[:,1]/H-.5)
    xy=p+rng.normal(0,.6,p.shape); q0=rng.normal(0,1,(n,3)); R=exp(q0*2e-4)@R; C=C+rng.normal(0,.002,C.shape)*0; X=X+rng.normal(0,1,X.shape)*1e-3*np.abs(X).mean()
row=rowof(xy); hold=(rng.random(len(k))<.15)
cn=np.bincount(j[~hold],minlength=M); hold&=cn[j]>=4; u=~hold
def res(L,tau,R,C,X,sel): p,*_=model(R,C,X,L,tau,k[sel],j[sel],row[sel]); return xy[sel]-p
def stat(e): a=np.linalg.norm(e,axis=1); return f"median {np.median(a):.4f} mean(min(|e|,4)) {np.minimum(a,4).mean():.4f}"
print(mode,"obs",len(k),"points",M,"images with velocity",ok.sum(),"| start train",stat(res(lens,tau,R,C,X,u)),flush=True)
K,J,Ro=k[u],j[u],row[u]; N=len(K); lam=1e-4; free=mode!="none"; sc=np.array([f,1000,1000,1,1,1,1]); prev=1e9
def objective(e): a=np.linalg.norm(e,axis=1); return np.where(a<1.5,a*a,3*a-2.25).sum()
for it in range(int(sys.argv[5]) if len(sys.argv)>5 else 14):
    vo=vel(R,C); p,Xc,D,t=model(R,C,X,lens,tau,K,J,Ro,vo); e=xy[u]-p; obj=objective(e); wt=np.sqrt(1/np.maximum(1,np.linalg.norm(e,axis=1)/1.5))
    Lk=lens[gi[K]] if nl==7 else lens; Q=Xc+D*(t*Ro)[:,None]; h=1e-6; dP=np.stack([(project(Q+h*np.eye(3)[a]*Q[:,2:],Lk)-p)/(h*Q[:,2:]) for a in range(3)],2)                 # 2x3
    RK=R[K]; Jx=dP@RK; Z=np.zeros(N); sk=np.stack([np.stack([Z,Xc[:,2],-Xc[:,1]],1),np.stack([-Xc[:,2],Z,Xc[:,0]],1),np.stack([Xc[:,1],-Xc[:,0],Z],1)],1); Jr=dP@sk; Jc=-Jx
    Jl=np.stack([(project(Q,Lk+1e-6*sc*np.eye(7)[a])-p)/1e-6 for a in range(7)],2); Jt=(dP@(D*Ro[:,None])[:,:,None])[:,:,0]
    # columns: rot 3n, centre 3n, lens 7, tau
    r_=np.repeat(np.arange(2*N),3); cols=lambda base:np.repeat(base[:,None,:],2,1).reshape(-1)
    ww=np.repeat(wt,2); Jr,Jc,Jx,Jl,Jt=[a*wt.reshape((-1,)+(1,)*(a.ndim-1)) for a in(Jr,Jc,Jx,Jl,Jt)]
    a3=np.arange(3); cam=sp.csr_matrix((np.r_[Jr.reshape(-1),Jc.reshape(-1),Jl.reshape(-1),Jt.reshape(-1)],(np.r_[r_,r_,np.repeat(np.arange(2*N),7),np.arange(2*N)],np.r_[cols(3*K[:,None]+a3),cols(3*n+3*K[:,None]+a3),(6*n+7*np.repeat(gi[K] if nl==7 else 0*K,2)[:,None]+np.arange(7)).reshape(-1),6*n+7*nl+np.repeat(gi[K] if ng==7 else 0*K,2)])),(2*N,6*n+7*nl+ng))
    pj=sp.csr_matrix((Jx.reshape(-1),(r_,cols(3*J[:,None]+a3))),(2*N,3*M)); b=(e*wt[:,None]).reshape(-1)
    V=np.zeros((M,3,3)); np.add.at(V,J,np.einsum("nab,nac->nbc",Jx,Jx)); V+=np.eye(3)*(1e-9*np.trace(V,axis1=1,axis2=2).mean()+lam*np.einsum("nii->n",V)[:,None,None]/3); Vi=np.linalg.inv(V)
    Vs=sp.bsr_matrix((Vi,np.arange(M),np.arange(M+1)),(3*M,3*M)).tocsr(); Wm=(cam.T@pj).tocsr(); gc,gp=cam.T@b,pj.T@b; U=(cam.T@cam).toarray(); WV=Wm@Vs; Sx=U-(WV@Wm.T).toarray(); g=gc-WV@gp
    dg=np.diag(U).copy(); Sx[np.diag_indices_from(Sx)]+=lam*dg+1e-9*dg.max()*0+1e-12
    if not free: Sx[6*n+7*nl:,:]=0; Sx[:,6*n+7*nl:]=0; Sx[-1,-1]=1; g[6*n+7*nl:]=0
    # gauge: first camera pose fixed weakly, by the damping
    d=np.linalg.solve(Sx,g); dx=(Vs@(gp-Wm.T@d)).reshape(-1,3)
    R2=exp(-d[:3*n].reshape(-1,3)*-1)@R if False else exp(d[:3*n].reshape(-1,3))@R; C2=C+d[3*n:6*n].reshape(-1,3); X2=X+dx; L2=lens+d[6*n:6*n+7*nl].reshape(nl,7)*sc; tau2=tau+d[6*n+7*nl:]
    o2=objective(res(L2,tau2,R2,C2,X2,u))
    if o2<obj: R,C,X,lens,tau=R2,C2,X2,L2,tau2; lam=max(lam/5,1e-8)
    else: lam*=10
    print(f"[{time.time()-t0:5.0f}s] it {it} obj {obj:.0f}->{o2:.0f} tau ms {np.round(tau*1e3,2).tolist()} f {np.round(lens[:,0],1).tolist()}",flush=True)
    if 0<=(obj-o2)/obj<1e-5: break
ci=np.sqrt(np.diag(np.linalg.inv(Sx))[6*n+7*nl:]*objective(res(lens,tau,R,C,X,u))/(2*N)) if free else 0
print("RESULT",mode,"tau ms",np.round(tau*1e3,2).tolist(),"formal sd ms",np.round(np.atleast_1d(ci)*1e3,3).tolist(),"| train",stat(res(lens,tau,R,C,X,u)),"| held-out",stat(res(lens,tau,R,C,X,hold)),"n",hold.sum())
eh=np.linalg.norm(res(lens,tau,R,C,X,hold),axis=1); print("held-out median by altitude",{g:round(float(np.median(eh[gi[k[hold]]==i])),4) for i,g in enumerate(GN)}); np.savez(f"{S}/sfm/c3_{OUTN}.npz",R=R,C=C,lens=lens,tau=tau,X=X,pid=ppid[c],eh=eh,kh=k[hold],jh=j[hold])
