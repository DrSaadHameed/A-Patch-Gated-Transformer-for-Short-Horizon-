import numpy as np
from pathlib import Path

def load(root):
    import wfdb
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    names=[f'bidmc{i:02d}' for i in range(1,54)]
    if not all((root/(n+'.dat')).exists() for n in names): wfdb.dl_database('bidmc',str(root),records=names,annotators=[])
    rows=[]
    for i,n in enumerate(names,1):
        r=wfdb.rdrecord(str(root/n)); assert r.fs==125 and r.sig_len==60001
        z=r.p_signal[:,[r.sig_name.index(c) for c in ['PLETH','RESP','II']]].T
        for s in range(0,58752,250):
            if s+1250<=z.shape[1]: rows.append((i,s,z[:,s:s+1000],z[0,s+1000:s+1250]))
    ids,starts,x,y=map(np.asarray,zip(*rows)); assert len(ids)==12508
    return ids,starts,x,y

def stats(x):
    m=np.median(x,axis=-1,keepdims=True); s=1.4826*np.median(abs(x-m),axis=-1,keepdims=True); return m,s

def normalize(x,y,floor):
    m,s=stats(x); deg=s[:,0,0]<floor[0,0]; s=np.maximum(s,floor); return ((x-m)/s).astype('float32'),((y-m[:,0])/s[:,0]).astype('float32'),s[:,0,0],deg
