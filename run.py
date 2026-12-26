import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from models import Transformer,DLinear,LSTM,TCN
from data import load,stats,normalize

def build(name,cfg):
    kw={k:v for k,v in cfg.items() if k!='lr'}
    return {'dlinear':lambda:DLinear(),'lstm':lambda:LSTM(**kw),'tcn':lambda:TCN(**kw)}.get(name,lambda:Transformer(name,**kw))()
SELECTED={'dlinear':dict(lr=.001),'lstm':dict(h=64,p=0,lr=.001),'tcn':dict(c=32,p=.2,lr=.001),'patchtst':dict(d=64,k=2,a=8,p=.2,lr=.001),'itransformer':dict(d=128,k=3,a=8,p=.1,lr=.001),'ungated':dict(d=128,k=3,a=8,p=.1,lr=.0003),'gated':dict(d=128,k=3,a=4,p=.2,lr=.0003)}
def predict(model,x):
    model.eval()
    with torch.no_grad(): return torch.cat([model(t) for t in torch.from_numpy(x).split(64)]).numpy()
def fit(name,cfg,seed,x,y,v,w,epochs):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed); model=build(name,cfg); opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.01); dl=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=64,shuffle=True); total=epochs*len(dl); warm=max(1,int(.05*total)); sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda t:(t+1)/warm if t<warm else .5*(1+np.cos(np.pi*(t-warm)/max(1,total-warm)))); best=float('inf'); state=None; wait=0
    for epoch in range(epochs):
        model.train()
        for a,b in dl:
            opt.zero_grad(); loss=(model(a)-b).square().mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); sched.step()
        pred=predict(model,v); mse=float(np.mean((pred-w)**2))
        if mse<best: best=mse; state={k:t.detach().clone() for k,t in model.state_dict().items()}; wait=0
        else: wait+=1
        if wait>=10: break
    model.load_state_dict(state); return model,float(np.mean(abs(predict(model,v)-w)))
def cycle(x):
    out=[]
    for a in x[:,0]:
        z=a-a.mean(); t=max(range(41,189),key=lambda j:np.dot(z[j:],z[:-j])); out.append(np.resize(a[-t:],250))
    return np.array(out)
def metrics(p,y,s):
    e=p-y; w=abs(e).mean(1); return dict(mae=float(w.mean()),rmse=float(np.sqrt(np.mean(e**2))),amplitude_mae=float(np.mean(abs(e)*s[:,None])),amplitude_rmse=float(np.sqrt(np.mean((e*s[:,None])**2))),quantiles=np.quantile(w,[.5,.9,.99]).tolist(),horizon=abs(e).mean(0).tolist())
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='data'); ap.add_argument('--output',default='results'); ap.add_argument('--epochs',type=int,default=100); ap.add_argument('--models',nargs='+',default=list(SELECTED)); ap.add_argument('--seeds',nargs='+',type=int,default=list(range(5))); args=ap.parse_args(); torch.set_num_threads(1); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    ids,starts,raw,target=load(args.data); tr=ids<=30; va=(ids>30)&(ids<=40); te=ids>40; floor=np.maximum(.05*np.median(stats(raw[tr])[1],axis=0),1e-8); x,y,s,deg=normalize(raw,target,floor); tr=tr&~deg; report={}; preds={}
    for name,p in [('persistence',np.repeat(x[te,0,-1,None],250,1)),('cycle',cycle(x[te]))]: preds[name]=[p]; report[name]=[metrics(p,y[te],s[te])]
    for name in args.models:
        report[name]=[]; preds[name]=[]
        for seed in args.seeds:
            cfg=SELECTED[name]; model,val=fit(name,cfg,seed,x[tr],y[tr],x[va],y[va],args.epochs); p=predict(model,x[te]); preds[name].append(p); m=metrics(p,y[te],s[te]); m.update(seed=seed,validation_mae=val,parameters=sum(t.numel() for t in model.parameters())); report[name].append(m); torch.save(model.state_dict(),out/f'{name}_{seed}.pt')
    np.savez_compressed(out/'predictions.npz',target=y[te],record=ids[te],start=starts[te],scale=s[te],**{k:np.stack(v) for k,v in preds.items()}); (out/'metrics.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__': main()
