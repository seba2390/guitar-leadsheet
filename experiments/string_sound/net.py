"""The network: a note's picture in, its string out. With sound=False it only knows the pitch and the tuning."""
import numpy as np,torch
from torch import nn
class Net(nn.Module):
    def __init__(s,sound=True,ch=24,hid=128,drop=.3):
        super().__init__(); s.sound=sound
        if sound:
            s.conv=nn.Sequential(nn.Conv2d(8,ch,3,stride=(1,2),padding=1),nn.BatchNorm2d(ch),nn.ReLU(),nn.Conv2d(ch,ch,3,stride=(2,1),padding=1),nn.BatchNorm2d(ch),nn.ReLU(),nn.Conv2d(ch,2*ch,3,stride=(1,2),padding=1),nn.BatchNorm2d(2*ch),nn.ReLU(),nn.Conv2d(2*ch,16,1),nn.ReLU())
            s.a=nn.Sequential(nn.Flatten(),nn.Dropout(drop),nn.LazyLinear(hid),nn.ReLU()); s.m=nn.Sequential(nn.Flatten(),nn.Linear(3*48,32),nn.ReLU())
        s.p=nn.Sequential(nn.Linear(53+12,48),nn.ReLU()); s.o=nn.Sequential(nn.Dropout(drop),nn.Linear(48+(hid+32 if sound else 0),64),nn.ReLU(),nn.Linear(64,6))
    def forward(s,P,M,midi,fret):
        ok=(fret>=0)&(fret<=22); one=torch.nn.functional.one_hot((midi-36).clamp(0,52),53).float(); x=s.p(torch.cat([one,fret.float().clamp(-12,24)/12,ok.float()],1))
        if s.sound: x=torch.cat([x,s.a(s.conv(P)),s.m(M)],1)
        return s.o(x).masked_fill(~ok,-1e4)
def shake(P,M,rng):
    """another amplifier, room and pickup: overtones louder or softer, a little noise"""
    n=len(P); k=torch.linspace(0,1,24); g=sum(torch.randn(n,1)*.09*torch.cos(np.pi*j*k[None]) for j in range(5)); P=(P+g[:,None,:,None]+(torch.rand(n,1,1,1)-.5)*.1+torch.randn_like(P)*.02).clamp(0,1.2)
    k=torch.linspace(0,1,48); g=sum(torch.randn(n,1)*.09*torch.cos(np.pi*j*k[None]) for j in range(5)); return P,(M+g[:,None]+torch.randn_like(M)*.02).clamp(0,1.2)
def fit(D,tr,sound=True,steps=1000,batch=128,lr=2e-3,seed=0,w=None,net=None,label=None,smooth=.03,say=None):
    """D: P M midi fret string; tr: rows to learn from, drawn as often as w says"""
    torch.manual_seed(seed); net=net or Net(sound); y=D["string"] if label is None else label; w=torch.ones(len(tr)) if w is None else torch.as_tensor(w,dtype=torch.float); tr=torch.as_tensor(tr)
    net(D["P"][:2].float(),D["M"][:2].float(),D["midi"][:2],D["fret"][:2]); opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=.02); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,steps)
    net.train()
    for q in range(steps):
        i=tr[torch.multinomial(w,batch,replacement=True)]; P,M=D["P"][i].float(),D["M"][i].float()
        if sound: P,M=shake(P,M,None)
        o=net(P,M,D["midi"][i],D["fret"][i]); ls=torch.log_softmax(o,1); ok=D["fret"][i]; ok=(ok>=0)&(ok<=22); loss=-((1-smooth)*ls.gather(1,y[i][:,None])[:,0]+smooth*(ls.masked_fill(~ok,0).sum(1)/ok.sum(1))).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if say and q%say==say-1: print(q+1,round(loss.item(),3),flush=True)
    return net.eval()
@torch.no_grad()
def prob(net,D,ix):
    return torch.cat([torch.softmax(net(D["P"][i].float(),D["M"][i].float(),D["midi"][i],D["fret"][i]),1) for i in torch.as_tensor(ix).split(2048)]) if len(ix) else torch.zeros(0,6)
