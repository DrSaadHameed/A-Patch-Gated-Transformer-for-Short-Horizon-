import torch
from torch import nn
import torch.nn.functional as F
class Block(nn.Module):
    def __init__(self,d,a,p,gated=False):
        super().__init__(); self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d); self.qkv=nn.Linear(d,3*d); self.out=nn.Linear(d,d); self.a=a; self.drop=nn.Dropout(p); self.ff=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Dropout(p),nn.Linear(4*d,d)); self.gate=nn.Linear(d,1) if gated else None
        if gated: nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)
    def forward(self,x):
        b,n,d=x.shape; u=self.n1(x); q,k,v=self.qkv(u).reshape(b,n,3,self.a,d//self.a).permute(2,0,3,1,4); z=q@k.transpose(-1,-2)/(d//self.a)**.5
        self.g=None
        if self.gate is not None:
            self.g=self.gate(u).sigmoid().squeeze(-1); z=z+F.logsigmoid(self.gate(u)).squeeze(-1)[:,None,None,:]
        x=x+self.drop(self.out((self.drop(z.softmax(-1))@v).transpose(1,2).reshape(b,n,d))); return x+self.drop(self.ff(self.n2(x)))
class Transformer(nn.Module):
    def __init__(self,kind='gated',d=128,k=3,a=4,p=.2,patch=25,c=3):
        super().__init__(); self.kind=kind; self.patch=16 if kind=='patchtst' else patch; self.c=c
        n=3 if kind=='itransformer' else 124 if kind=='patchtst' else 1000//patch
        self.embed=nn.Linear(1000 if kind=='itransformer' else 16 if kind=='patchtst' else c*patch,d); self.pos=nn.Parameter(torch.zeros(1,n,d)) if kind!='itransformer' else None
        self.blocks=nn.ModuleList([Block(d,a,p,kind=='gated') for _ in range(k)]); self.norm=nn.LayerNorm(d); self.head=nn.Linear(d if kind=='itransformer' else n*d,250)
    def forward(self,x):
        if self.kind=='itransformer': t=x
        elif self.kind=='patchtst': t=x[:,0].unfold(-1,16,8)
        else: t=x.transpose(1,2).reshape(len(x),-1,self.patch*self.c)
        t=self.embed(t); t=t+self.pos if self.pos is not None else t
        for block in self.blocks: t=block(t)
        t=self.norm(t); return self.head(t[:,0] if self.kind=='itransformer' else t.flatten(1))
class DLinear(nn.Module):
    def __init__(self): super().__init__(); self.a=nn.Linear(1000,250); self.b=nn.Linear(1000,250)
    def forward(self,x):
        x=x[:,0]; t=F.avg_pool1d(F.pad(x[:,None],(12,12),mode='replicate'),25,stride=1).squeeze(1); return self.a(t)+self.b(x-t)
class LSTM(nn.Module):
    def __init__(self,h=64,p=0): super().__init__(); self.r=nn.LSTM(3,h,2,batch_first=True,dropout=p); self.head=nn.Linear(h,250)
    def forward(self,x): return self.head(self.r(x.transpose(1,2))[0][:,-1])
class Residual(nn.Module):
    def __init__(self,i,o,d,p):
        super().__init__(); self.d=d; self.a=nn.Conv1d(i,o,3,dilation=d); self.b=nn.Conv1d(o,o,3,dilation=d); self.skip=nn.Conv1d(i,o,1) if i!=o else nn.Identity(); self.drop=nn.Dropout(p)
    def forward(self,x):
        y=self.drop(F.relu(self.a(F.pad(x,(2*self.d,0))))); y=self.drop(F.relu(self.b(F.pad(y,(2*self.d,0))))); return F.relu(y+self.skip(x))
class TCN(nn.Module):
    def __init__(self,c=32,p=.2): super().__init__(); self.net=nn.Sequential(*[Residual(3 if i==0 else c,c,2**i,p) for i in range(8)]); self.head=nn.Linear(c,250)
    def forward(self,x): return self.head(self.net(x)[:,:,-1])
