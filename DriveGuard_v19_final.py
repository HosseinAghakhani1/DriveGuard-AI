"""DriveGuard research prototype: synthetic two-lane trajectory forecasting.
Requires PyTorch. Not validated for real driving. Run --help for options.
"""
import argparse, json, os, math, html, time
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
F=25
class PhysicsSix(torch.nn.Module):
 def forward(self,x,m):
  t=torch.arange(4,device=x.device)*.2; w=m[:,:,-4:].float(); tc=(t-(w*t).sum(-1,keepdim=True)/w.sum(-1,keepdim=True).clamp_min(1))*w
  v=(tc[...,None]*(x[:,:,-4:]-x[:,:,-1:])).sum(-2)/tc.square().sum(-1,keepdim=True).clamp_min(1e-6)
  speed=v.norm(dim=-1).clamp(0,35); yaw=torch.atan2(v[...,1],v[...,0]); p=torch.zeros_like(v)[:,:,None].expand(-1,-1,6,-1).clone(); speed=speed[:,:,None].expand(-1,-1,6); yaw=yaw[:,:,None].expand_as(speed)
  acc=x.new_tensor([0,-3,2,0,0,-6]); steer=x.new_tensor([0,0,0,.035,-.035,0]); path=[]
  for i in range(25):
   new=(speed+acc*.2).clamp(0,35); mid=(speed+new)/2; dy=mid/2.7*steer.tan()*.2; p=p+.2*mid[...,None]*torch.stack(((yaw+dy/2).cos(),(yaw+dy/2).sin()),-1); yaw=yaw+dy; speed=new; path.append(p)
  return torch.stack(path,-2)

class Traffic(Dataset):
 def __init__(self,n,seed,shift=False, stress=False): self.n=n; self.seed=seed; self.shift=shift; self.stress=stress
 def __len__(self): return self.n
 def __getitem__(self,i):
  g=torch.Generator().manual_seed(self.seed+i); v=(18 if self.shift else 8)+torch.rand(6,generator=g)*8; lane=torch.arange(6)%2; p=torch.stack((torch.arange(6)*9.+torch.rand(6,generator=g)*3,lane*3.6),1); target=p[:,1].clone(); seq=[]; switch_time=int(torch.randint(6,23,(1,),generator=g)); brake_time=int(torch.randint(12,28,(1,),generator=g)); brake_agent=int(torch.randint(0,6,(1,),generator=g)); brake=bool(torch.rand((),generator=g)<.35)
  if self.stress and i%2==0:
   p[2,0]=p[0,0]+8+torch.rand((),generator=g)*4; v[0]=18; v[2]=8; brake=True; brake_agent=2; brake_time=12
  for t in range(37):
   seq.append(p.clone()); d=p[None]-p[:,None]; valid=(d[...,0]>0)&(d[...,1].abs()<2); gap,idx=d[...,0].masked_fill(~valid,1000).min(-1); a=torch.where(valid.any(-1),(.5*(v[idx]-v)+.15*(gap-5-1.2*v)).clamp(-5,2),torch.zeros_like(v)); switch=(gap<18)&(t==switch_time); target=torch.where(switch,3.6-target,target); a[brake_agent]=-5 if brake and brake_time<=t<brake_time+5 else a[brake_agent]; v=(v+.2*a).clamp(0,30); p=p.clone(); p[:,0]+=.2*v; p[:,1]+=.2*(target-p[:,1]).clamp(-1.5,1.5)
  s=torch.stack(seq,1); obs=s[:,:12].clone(); obs[:,:-1]+=torch.randn(6,11,2,generator=g)*.08; return obs,s[:,12:]-s[:,11:12],torch.ones(6,12,dtype=torch.bool),0
class CachedTraffic(Dataset):
 """Materialize deterministic scenes once in compact CPU tensors."""
 def __init__(self,source):
  n=len(source)
  x,y,m,_=source[0]
  self.x=torch.empty((n,*x.shape),dtype=x.dtype)
  self.y=torch.empty((n,*y.shape),dtype=y.dtype)
  self.m=torch.empty((n,*m.shape),dtype=m.dtype)
  for i in range(n):
   x,y,m,_=source[i]; self.x[i]=x; self.y[i]=y; self.m[i]=m
 def __len__(self): return len(self.x)
 def __getitem__(self,i): return self.x[i],self.y[i],self.m[i],0
 @property
 def storage_bytes(self): return sum(t.numel()*t.element_size() for t in (self.x,self.y,self.m))

class Joint(nn.Module):
 def __init__(self):
  super().__init__(); self.base=PhysicsSix(); self.net=nn.Sequential(nn.Linear(8,64),nn.GELU(),nn.Linear(64,4)); nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
 def forward(self,x,m):
  p=x[:,:,-1]; v=(p-x[:,:,-4])/.6; d=p[:,None]-p[:,:,None]; valid=(d[...,0]>0)&(d[...,1].abs()<2); gap,idx=d[...,0].masked_fill(~valid,100).min(-1); dv=v[...,0].gather(1,idx)-v[...,0]; z=torch.stack((v[...,0]/20,v[...,1],gap/30,dv/10,valid.any(-1).float(),p[...,1]/3.6,(x[:,:,-1,1]-x[:,:,0,1]),(v[...,0]-(x[:,:,-4,0]-x[:,:,-7,0])/.6)), -1); c=self.net(z); t=torch.arange(1,26,device=x.device)*.2; delta=c[:,:,:2,None]*t+c[:,:,2:,None]*t.square(); return self.base(x,m)+delta.transpose(-1,-2)[:,:,None]

class Diverse(Joint):
 def __init__(self):
  super().__init__(); self.mode=nn.Sequential(nn.Linear(8,64),nn.GELU(),nn.Linear(64,24)); nn.init.zeros_(self.mode[-1].weight); nn.init.zeros_(self.mode[-1].bias)
 def forward(self,x,m):
  p=x[:,:,-1]; v=(p-x[:,:,-4])/.6; d=p[:,None]-p[:,:,None]; valid=(d[...,0]>0)&(d[...,1].abs()<2); gap,idx=d[...,0].masked_fill(~valid,100).min(-1); dv=v[...,0].gather(1,idx)-v[...,0]; z=torch.stack((v[...,0]/20,v[...,1],gap/30,dv/10,valid.any(-1).float(),p[...,1]/3.6,x[:,:,-1,1]-x[:,:,0,1],v[...,0]-(x[:,:,-4,0]-x[:,:,-7,0])/.6),-1)
  c=self.mode(z).reshape(*z.shape[:-1],6,2,2); t=torch.arange(1,26,device=x.device)*.2; delta=c[...,0,:].unsqueeze(-2)*t[:,None]+c[...,1,:].unsqueeze(-2)*t[:,None].square(); return super().forward(x,m)+delta

class TemporalDiverse(Diverse):
 def __init__(self):
  super().__init__()
  self.temporal=nn.GRU(5,32,batch_first=True)
  self.attention=nn.MultiheadAttention(32,4,batch_first=True)
  self.head=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,24))
  nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
 def forward(self,x,m):
  b,a,h,_=x.shape
  rel=(x-x[:,:,-1:])/10
  vel=torch.diff(x,dim=2,prepend=x[:,:,:1])/4
  z=torch.cat((rel,vel,m[...,None].float()),-1)
  _,state=self.temporal(z.reshape(b*a,h,5))
  state=state[-1].reshape(b,a,32)
  context,_=self.attention(state,state,state,need_weights=False)
  c=self.head(torch.cat((state,context),-1)).reshape(b,a,6,2,2)
  t=torch.arange(1,F+1,device=x.device)*.2
  delta=c[...,0,:].unsqueeze(-2)*t[:,None]+c[...,1,:].unsqueeze(-2)*t[:,None].square()
  return super().forward(x,m)+delta

class SplineDiverse(TemporalDiverse):
 def __init__(self):
  super().__init__()
  self.spline=nn.Sequential(nn.Linear(64,96),nn.GELU(),nn.Linear(96,6*5*2))
  nn.init.zeros_(self.spline[-1].weight); nn.init.zeros_(self.spline[-1].bias)
 def forward(self,x,m):
  b,a,h,_=x.shape
  rel=(x-x[:,:,-1:])/10
  vel=torch.diff(x,dim=2,prepend=x[:,:,:1])/4
  z=torch.cat((rel,vel,m[...,None].float()),-1)
  _,state=self.temporal(z.reshape(b*a,h,5))
  state=state[-1].reshape(b,a,32)
  context,_=self.attention(state,state,state,need_weights=False)
  knots=self.spline(torch.cat((state,context),-1)).reshape(b*a*6,5,2)
  knots=torch.cat((torch.zeros_like(knots[:,:1]),knots),1)
  # Piecewise linear acceleration residual, integrated twice at 0.2 s.
  t=torch.arange(1,F+1,device=x.device)*5/F
  lo=t.floor().long().clamp_max(4); frac=(t-lo)[None,:,None]
  acc=3*torch.tanh(knots[:,lo]*(1-frac)+knots[:,lo+1]*frac)
  delta=(acc.cumsum(1)-.5*acc).cumsum(1)*.04
  return super().forward(x,m)+delta.reshape(b,a,6,F,2)

class ProbabilisticDiverse(SplineDiverse):
 def __init__(self):
  super().__init__()
  self.probability=nn.Sequential(nn.Linear(32+4,64),nn.GELU(),nn.Linear(64,6))
 def encode(self,x,m):
  b,a,h,_=x.shape
  z=torch.cat(((x-x[:,:,-1:])/10,torch.diff(x,dim=2,prepend=x[:,:,:1])/4,m[...,None].float()),-1)
  _,state=self.temporal(z.reshape(b*a,h,5))
  state=state[-1].reshape(b,a,32)
  context,_=self.attention(state,state,state,need_weights=False)
  return state,torch.cat((state,context),-1)
 def predict_both(self,x,m):
  b,a,_,_=x.shape
  state,features=self.encode(x,m)
  t=torch.arange(1,F+1,device=x.device)*.2
  c=self.head(features).reshape(b,a,6,2,2)
  delta=c[...,0,:].unsqueeze(-2)*t[:,None]+c[...,1,:].unsqueeze(-2)*t[:,None].square()
  knots=self.spline(features).reshape(b*a*6,5,2)
  knots=torch.cat((torch.zeros_like(knots[:,:1]),knots),1)
  lo=t.floor().long().clamp_max(4); frac=(t-lo)[None,:,None]
  acc=3*torch.tanh(knots[:,lo]*(1-frac)+knots[:,lo+1]*frac)
  mu=Diverse.forward(self,x,m)+delta+(acc.cumsum(1)-.5*acc).cumsum(1).reshape(b,a,6,F,2)*.04
  p=x[:,:,-1]; v=(p-x[:,:,-4])/.6
  d=p[:,None]-p[:,:,None]; valid=(d[...,0]>0)&(d[...,1].abs()<2)
  gap,idx=d[...,0].masked_fill(~valid,100).min(-1)
  extra=torch.stack((v[...,0]/20,p[...,1]/3.6,gap/30,(v[...,0].gather(1,idx)-v[...,0])/10),-1)
  logits=self.probability(torch.cat((state,extra),-1))
  if getattr(self,"risk_attention_enabled",False):
   logits=logits+self.risk_rank(features[...,32:])
  return mu,logits
 def forward(self,x,m): return self.predict_both(x,m)[0]
 def mode_logits(self,x,m): return self.predict_both(x,m)[1]

class TCNProbabilistic(ProbabilisticDiverse):
 def __init__(self):
  super().__init__()
  del self.temporal
  self.input_projection=nn.Conv1d(5,32,1)
  self.tcn=nn.ModuleList([nn.Conv1d(32,32,3,dilation=d) for d in (1,2,4)])
  self.risk_attention_enabled=False
  self.risk_strength=nn.Parameter(torch.zeros(4))
  self.risk_rank=nn.Linear(32,6,bias=False)
  nn.init.normal_(self.risk_rank.weight,std=.01)
  self.deviation_enabled=False
  self.deviation=nn.Sequential(nn.Linear(8,32),nn.GELU(),nn.Linear(32,32))
  nn.init.zeros_(self.deviation[-1].weight); nn.init.zeros_(self.deviation[-1].bias)
  self.norms=nn.ModuleList([nn.LayerNorm(32) for _ in range(3)])
 def encode(self,x,m):
  b,a,h,_=x.shape
  z=torch.cat(((x-x[:,:,-1:])/10,torch.diff(x,dim=2,prepend=x[:,:,:1])/4,m[...,None].float()),-1)
  z=z.masked_fill(~m[...,None],0).reshape(b*a,h,5).transpose(1,2)
  z=self.input_projection(z)
  for d,conv,norm in zip((1,2,4),self.tcn,self.norms):
   update=nn.functional.gelu(conv(nn.functional.pad(z,(2*d,0))))
   z=norm((z+update).transpose(1,2)).transpose(1,2)
  state=z[:,:,-1].reshape(b,a,32)
  if self.deviation_enabled:
   # Historical observations only; adjacent valid pairs and triples.
   valid=m[:,:,1:] & m[:,:,:-1]
   v=torch.diff(x,dim=2)/.2
   v=v.masked_fill(~valid[...,None],0)
   mean=v.sum(2)/valid.sum(2,keepdim=True).clamp_min(1)
   av=valid[:,:,1:] & valid[:,:,:-1]
   acc=(torch.diff(v,dim=2)/.2).masked_fill(~av[...,None],0)
   am=acc.sum(2)/av.sum(2,keepdim=True).clamp_min(1)
   recent=v[:,:,-1]-mean
   pos=x[:,:,-1]; dist=(pos[:,:,None]-pos[:,None]).norm(dim=-1)
   w=torch.exp(-dist/20)*m[:,:,-1][:,None,:]*m[:,:,-1][:,:,None]
   w=w.masked_fill(torch.eye(a,device=x.device,dtype=torch.bool)[None],0)
   neighbor=torch.bmm(w,mean)/w.sum(-1,keepdim=True).clamp_min(1e-6)
   relative=torch.where(w.sum(-1,keepdim=True)>0,mean-neighbor,0.)
   features=torch.cat((recent/10,am/5,relative/10,mean/20),-1)
   state=state+self.deviation(features)*m[:,:,-1,None]
  if self.risk_attention_enabled:
   # Historical relative motion only; closest approach under constant velocity.
   valid=m[:,:,-1] & m[:,:,-2]
   p=x[:,:,-1].masked_fill(~valid[...,None],0)
   v=((x[:,:,-1]-x[:,:,-2])/.2).masked_fill(~valid[...,None],0)
   r=p[:,None]-p[:,:,None]; u=v[:,None]-v[:,:,None]
   tc=(-(r*u).sum(-1)/u.square().sum(-1).clamp_min(1e-6)).clamp(0,5)
   closest=(r+tc[...,None]*u).norm(dim=-1)
   score=torch.exp(-closest/5-tc/5)
   pair=valid[:,:,None]&valid[:,None,:]
   score=score.masked_fill(~pair | torch.eye(a,device=x.device,dtype=torch.bool)[None],0)
   bias=score[:,None]*self.risk_strength.tanh()[None,:,None,None]*4
   # Keep a finite self key even for missing agents to avoid all-masked rows.
   allowed=valid[:,None,:] | torch.eye(a,device=x.device,dtype=torch.bool)[None]
   bias=bias.masked_fill(~allowed[:,None],float('-inf')).reshape(b*4,a,a)
   context,_=self.attention(state,state,state,attn_mask=bias,need_weights=False)
   context=context.masked_fill(~valid[...,None],0)
  else:
   context,_=self.attention(state,state,state,need_weights=False)
  return state,torch.cat((state,context),-1)

class SVDResidual(TCNProbabilistic):
 def __init__(self,rank):
  super().__init__()
  if not 1<=rank<=2*F: raise ValueError('invalid rank')
  self.rank=rank
  self.register_buffer('basis',torch.zeros(2*F,rank))
  self.register_buffer('residual_mean',torch.zeros(2*F))
  self.register_buffer('basis_ready',torch.tensor(False))
  self.coefficients=nn.Linear(64,6*rank)
  nn.init.zeros_(self.coefficients.weight); nn.init.zeros_(self.coefficients.bias)
 @torch.no_grad()
 def fit_basis(self,loader,device):
  rows=[]
  for x,y,m,_ in loader:
   x,y,m=x.to(device),y.to(device),m.to(device)
   base=self.base(x,m)
   idx=(base-y[:,:,None]).norm(dim=-1).mean(-1).argmin(-1)
   best=base.gather(2,idx[...,None,None,None].expand(-1,-1,1,F,2)).squeeze(2)
   rows.append((y-best).reshape(-1,2*F).cpu())
  r=torch.cat(rows); mean=r.mean(0); centered=r-mean
  _,sv,vh=torch.linalg.svd(centered,full_matrices=False)
  if self.rank>vh.shape[0]: raise ValueError('insufficient training residuals')
  basis=vh[:self.rank].T
  self.basis.copy_(basis); self.residual_mean.copy_(mean); self.basis_ready.fill_(True)
  return float(sv[:self.rank].square().sum()/sv.square().sum().clamp_min(1e-12))
 def predict_both(self,x,m):
  if not self.basis_ready: raise RuntimeError('fit training basis first')
  state,features=self.encode(x,m)
  b,a=state.shape[:2]
  residual=self.coefficients(features).reshape(b,a,6,self.rank)@self.basis.T+self.residual_mean
  mu=self.base(x,m)+residual.reshape(b,a,6,F,2)
  p=x[:,:,-1]; v=(p-x[:,:,-4])/.6
  d=p[:,None]-p[:,:,None]; valid=(d[...,0]>0)&(d[...,1].abs()<2)
  gap,idx=d[...,0].masked_fill(~valid,100).min(-1)
  extra=torch.stack((v[...,0]/20,p[...,1]/3.6,gap/30,(v[...,0].gather(1,idx)-v[...,0])/10),-1)
  logits=self.probability(torch.cat((state,extra),-1))
  if self.risk_attention_enabled: logits=logits+self.risk_rank(features[...,32:])
  return mu,logits

def coverage_select(mu, logits, k=6, radius=2.0):
 """Greedy weighted endpoint coverage; no future labels used."""
 with torch.no_grad():
  end=mu.detach()[...,-1,:].float()
  cover=torch.cdist(end,end)<=radius
  weights=logits.detach().float().softmax(-1)
  cover_float=cover.float()
  remaining=weights.clone()
  used=torch.zeros_like(weights,dtype=torch.bool)
  chosen=[]
  for _ in range(k):
   gain=(cover_float*remaining.unsqueeze(-2)).sum(-1)
   idx=gain.masked_fill(used,-float('inf')).argmax(-1,keepdim=True)
   chosen.append(idx)
   used.scatter_(-1,idx,True)
   covered=cover.gather(-2,idx.unsqueeze(-1).expand(*idx.shape,cover.shape[-1])).squeeze(-2)
   remaining=remaining.masked_fill(covered,0)
  idx=torch.cat(chosen,-1)
  # Assign each candidate to its nearest selected endpoint, preserving mass.
  selected=end.gather(-2,idx.unsqueeze(-1).expand(*idx.shape,2))
  assignment=torch.cdist(end,selected).argmin(-1)
  mass=torch.zeros_like(weights[...,:k]).scatter_add_(-1,assignment,weights)
  order=mass.argsort(-1,descending=True)
  idx=idx.gather(-1,order)
  assignment=order.argsort(-1).gather(-1,assignment)
 # Keep probability aggregation differentiable for selected output logits.
 mass=torch.zeros_like(logits[...,:k]).scatter_add(-1,assignment,logits.softmax(-1))
 return idx,mass.clamp_min(1e-12).log()


class ProposalResidual(SVDResidual):
 """32 trainable candidates; six outputs selected by optional weighted coverage."""
 def __init__(self,rank):
  super().__init__(rank)
  self.proposal_count=32
  self.coverage_enabled=False
  self.proposal_coeff=nn.Linear(64,32*rank)
  self.proposal_rank=nn.Linear(64,32)
  self.register_buffer('anchor_index',torch.arange(32)%6)
  nn.init.normal_(self.proposal_coeff.weight,std=.02)
  nn.init.normal_(self.proposal_coeff.bias,std=.2)
 def predict_candidates(self,x,m):
  if not self.basis_ready: raise RuntimeError('fit training basis first')
  state,features=self.encode(x,m)
  b,a=state.shape[:2]
  residual=self.proposal_coeff(features).reshape(b,a,32,self.rank)@self.basis.T+self.residual_mean
  mu=self.base(x,m).index_select(2,self.anchor_index)+residual.reshape(b,a,32,F,2)
  return mu,self.proposal_rank(features)
 def predict_both(self,x,m):
  mu,logits=self.predict_candidates(x,m)
  if self.coverage_enabled: idx,scores=coverage_select(mu,logits)
  else: scores,idx=logits.topk(6,dim=-1)
  return mu.gather(2,idx[...,None,None].expand(-1,-1,-1,F,2)),scores


def prediction(model,x,m):
    if model is None:
        return (x[:,:,-1]-x[:,:,-2])[:,:,None,None,:]*torch.arange(1,F+1,device=x.device)[None,None,None,:,None]
    out=model(x,m); return out[1] if isinstance(out,tuple) else out

@torch.no_grad()
def evaluate(model,loader,device):
    if model is not None: model.eval()
    sums=torch.zeros(5); n=0
    for x,y,m,_ in loader:
        x,y,m=x.to(device),y.to(device),m.to(device); err=(prediction(model,x,m)-y[:,:,None]).norm(dim=-1)
        sums+=torch.stack((err.mean(-1).amin(-1).sum(),err[...,-1].amin(-1).sum(),(err[...,-1].amin(-1)>2).sum(),err.mean(-1)[...,0].sum(),err[...,-1][...,0].sum())).cpu(); n+=y.shape[0]*y.shape[1]
    return dict(zip(('minADE','minFDE','miss_rate','mode0_ADE','mode0_FDE'),(sums/n).tolist()))


def scene_scores(mu,y):
    return (mu-y[:,:,None]).norm(dim=-1).amax(-1).amin(-1).amax(-1)

def conformal_quantile(scores,alpha=.05):
    if scores.numel()==0 or not torch.isfinite(scores).all(): raise ValueError('Invalid calibration scores')
    k=math.ceil((scores.numel()+1)*(1-alpha))
    if k>scores.numel(): return float('inf')
    if k<=0: return float('-inf')
    return scores.flatten().kthvalue(k).values.item()

def normalized_scene_scores(mu,y):
    # Input-only scale from dispersion across predicted modes, in metres.
    scale=(mu-mu.mean(dim=2,keepdim=True)).square().sum(-1).mean(2).sqrt().clamp_min(.25)
    error=(mu-y[:,:,None]).norm(dim=-1)/scale[:,:,None,:]
    return error.amax(-1).amin(-1).amax(-1),scale

@torch.no_grad()
def adaptive_scene_report(model,cal,test,device):
    def gather(loader):
        scores=[]; scales=[]
        for x,y,m,_ in loader:
            a,b=normalized_scene_scores(prediction(model,x.to(device),m.to(device)),y.to(device))
            scores.append(a.cpu()); scales.append(b.cpu())
        return torch.cat(scores),torch.cat(scales)
    cs,_=gather(cal); ts,scale=gather(test)
    q=conformal_quantile(cs)
    return dict(coverage=float((ts<=q).float().mean()),quantile=q if math.isfinite(q) else None,
                mean_radius_m=float((scale*q).mean()) if math.isfinite(q) else None,
                calibration_scenes=len(cs),test_scenes=len(ts),scope='simultaneous all agents and times; exchangeable scenes required')

class AdaptiveCalibration:
    def __init__(self,scores,alpha=.05,gamma=.005):
        self.scores=scores.detach().cpu(); self.target=self.alpha=alpha; self.gamma=gamma
    def threshold(self): return conformal_quantile(self.scores,self.alpha)
    def observe(self,score,issued_threshold):
        error=float(score>issued_threshold); self.alpha+=self.gamma*(self.target-error); return error

class OODDetector:
    def fit(self,features):
        self.mean=features.mean(0); z=features-self.mean
        cov=z.T@z/max(1,len(z)-1); self.precision=torch.linalg.pinv(cov+torch.eye(z.shape[-1],device=z.device)*.01)
        return self
    def score(self,features):
        z=features-self.mean; return ((z@self.precision)*z).sum(-1).clamp_min(0)

def obb_overlap(a,b,ha,hb,length=4.5,width=1.8):
    # Four separating axes; touching counts as overlap.
    ua=torch.stack((ha.cos(),ha.sin()),-1); ub=torch.stack((hb.cos(),hb.sin()),-1)
    va=torch.stack((-ua[...,1],ua[...,0]),-1); vb=torch.stack((-ub[...,1],ub[...,0]),-1)
    d=b-a; hit=torch.ones_like(ha,dtype=torch.bool)
    for axis in (ua,va,ub,vb):
        dot=lambda x:(x*axis).sum(-1).abs()
        extent=.5*length*(dot(ua)+dot(ub))+.5*width*(dot(va)+dot(vb))
        hit &= dot(d)<=extent+1e-6
    return hit

def path_headings(paths,origin):
    delta=torch.diff(paths,dim=-2,prepend=origin.unsqueeze(-2))
    heading=torch.atan2(delta[...,1],delta[...,0]); moving=delta.norm(dim=-1)>1e-4
    # Carry last available heading; stationary initial poses use road-axis assumption.
    prev=torch.zeros_like(heading[...,0]); out=[]
    for t in range(heading.shape[-1]):
        prev=torch.where(moving[...,t],heading[...,t],prev); out.append(prev)
    return torch.stack(out,-1)

def swept_obb(a,b,ha,hb,oa,ob,length=4.5,width=1.8):
    # Exact continuous SAT for linear translation and fixed heading per interval.
    a0=torch.cat((oa.unsqueeze(-2),a[...,:-1,:]),-2)
    b0=torch.cat((ob.unsqueeze(-2),b[...,:-1,:]),-2)
    ua=torch.stack((ha.cos(),ha.sin()),-1); ub=torch.stack((hb.cos(),hb.sin()),-1)
    va=torch.stack((-ua[...,1],ua[...,0]),-1); vb=torch.stack((-ub[...,1],ub[...,0]),-1)
    d=b0-a0; v=b-a-d
    lo=torch.zeros_like(ha); hi=torch.ones_like(ha); valid=torch.ones_like(ha,dtype=torch.bool)
    for axis in (ua,va,ub,vb):
        dot=lambda x:(x*axis).sum(-1)
        extent=.5*length*(dot(ua).abs()+dot(ub).abs())+.5*width*(dot(va).abs()+dot(vb).abs())+1e-6
        x=dot(d); speed=dot(v); static=speed.abs()<1e-8
        valid &= (~static)|(x.abs()<=extent)
        safe=torch.where(static,torch.ones_like(speed),speed)
        t1=(-extent-x)/safe; t2=(extent-x)/safe
        lo=torch.maximum(lo,torch.where(static,torch.zeros_like(lo),torch.minimum(t1,t2)))
        hi=torch.minimum(hi,torch.where(static,torch.ones_like(hi),torch.maximum(t1,t2)))
    return valid & (lo<=hi)

@torch.no_grad()
def collision_risk(logits,mu,sigma,origin,samples=128,radius=2.5,residuals=None,obb=False,ccd=False,return_details=False):
    # Independent agent modes and Gaussian residuals; disc approximation.
    b,a,k,t,d=mu.shape
    idx=torch.multinomial(logits.softmax(-1).reshape(b*a,k),samples,replacement=True).reshape(b,a,samples)
    ix=idx[...,None,None].expand(b,a,samples,t,d)
    noise=sigma.gather(2,ix)*torch.randn(b,a,samples,t,d,device=mu.device) if residuals is None else residuals[torch.randint(len(residuals),(b,a,samples),device=mu.device)]
    paths=mu.gather(2,ix)+noise+origin[:,:,None,None,:]
    i,j=torch.triu_indices(a,a,offset=1,device=paths.device)
    hit=torch.zeros((b,samples),dtype=torch.bool,device=paths.device)
    severity=torch.zeros((b,samples),device=paths.device)
    velocity=torch.diff(paths,dim=-2,prepend=origin[:,:,None,None,:].expand(b,a,samples,1,2))/.2 if return_details else None
    headings=path_headings(paths,origin[:,:,None,:].expand(b,a,samples,2)) if obb or ccd else None
    for u,v in zip(i.tolist(),j.tolist()):
        if ccd:
            overlap=swept_obb(paths[:,u],paths[:,v],headings[:,u],headings[:,v],origin[:,u,None,:].expand(b,samples,2),origin[:,v,None,:].expand(b,samples,2))
        else:
            overlap=obb_overlap(paths[:,u],paths[:,v],headings[:,u],headings[:,v]) if obb else (paths[:,u]-paths[:,v]).norm(dim=-1)<radius
        hit |= overlap.any(-1)
        # Equal 1500 kg masses: per-vehicle inelastic energy proxy, joules.
        if return_details:
            energy=187.5*(velocity[:,u]-velocity[:,v]).square().sum(-1)
            severity=torch.maximum(severity,energy.masked_fill(~overlap,0).amax(-1))
    probability=hit.float().mean(-1)
    if return_details:
        return probability, severity.mean(-1), severity.sum(-1)/hit.sum(-1).clamp_min(1)
    return probability



@torch.no_grad()
def collect(model,loader,device):
    model.eval(); rows=[]
    for x,y,m,_ in loader:
        x,y,m=x.to(device),y.to(device),m.to(device)
        mu,learned=model.predict_both(x,m) if hasattr(model,"predict_both") else (model(x,m),None); v=(x[:,:,-1]-x[:,:,-4])/.6
        p=x[:,:,-1]; d=p[:,None]-p[:,:,None]; valid=(d[...,0]>0)&(d[...,1].abs()<2); gap,idx=d[...,0].masked_fill(~valid,100).min(-1); closing=(v[...,0]-v[...,0].gather(1,idx)).clamp_min(0); ttc=torch.where(valid.any(-1),gap/closing.clamp_min(.1),100.); features=torch.cat((v.mean(1),v.std(1),gap.amin(1,keepdim=True),ttc.amin(1,keepdim=True).clamp_max(100)),1)
        rows.append((features.cpu(),mu.cpu(),y.cpu(),x[:,:,-1].cpu(),learned.cpu() if learned is not None else torch.zeros(*mu.shape[:3])))
    return tuple(torch.cat(z) for z in zip(*rows))

def wilson(success,n):
    if not n: return None
    z=1.95996398454; p=success/n; d=1+z*z/n
    center=(p+z*z/(2*n))/d; half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0.,center-half),min(1.,center+half)]

@torch.no_grad()
def performance(model,loader,device):
    model.eval(); x,_,m,_=next(iter(loader)); x,m=x.to(device),m.to(device)
    sync=lambda: torch.cuda.synchronize() if device=='cuda' else None
    for _ in range(3): model(x,m)
    sync(); times=[]
    if device=='cuda': torch.cuda.reset_peak_memory_stats()
    for _ in range(20):
        start=time.perf_counter(); model(x,m); sync(); times.append((time.perf_counter()-start)*1000)
    times.sort(); median=(times[9]+times[10])/2
    return dict(batch_size=len(x),median_batch_ms=median,p95_batch_ms=times[18],scenes_per_second=1000*len(x)/median,peak_cuda_allocated_mb=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None)

def risk_metrics(risk,event,threshold):
    pred=risk>=threshold; truth=event.bool()
    tp=int((pred&truth).sum()); fp=int((pred&~truth).sum()); fn=int((~pred&truth).sum()); tn=int((~pred&~truth).sum())
    ratio=lambda a,b: a/b if b else None
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,recall=ratio(tp,tp+fn),precision=ratio(tp,tp+fp),false_negative_rate=ratio(fn,tp+fn),false_positive_rate=ratio(fp,fp+tn),recall_ci95=wilson(tp,tp+fn),false_positive_rate_ci95=wilson(fp,fp+tn))

def calibrate_probability(r,e):
    # Fit only on risk calibration data; regularized logistic recalibration.
    prior=(e.sum()+1)/(len(e)+2)
    eligible=int(e.sum())>=10 and int((1-e).sum())>=10
    if not eligible: return lambda x:x, {'method':'identity','fit_supported':False}
    z=torch.logit(r.double().clamp(1e-4,1-1e-4))
    # Positive slope preserves ranking. Grid includes identity and shrinkage.
    a=torch.tensor([0.,.1,.25,.5,.75,1.,1.5,2.,3.],dtype=z.dtype)
    b=torch.linspace(-6,6,121,dtype=z.dtype)
    logits=a[:,None,None]*z[None,None,:]+b[None,:,None]
    loss=(torch.nn.functional.softplus(logits)-e.double()*logits).mean(-1)+.001*((a[:,None]-1)**2+b[None,:]**2)
    idx=int(loss.argmin()); slope=float(a[idx//len(b)]); intercept=float(b[idx%len(b)])
    return lambda x: torch.sigmoid(slope*torch.logit(x.clamp(1e-4,1-1e-4))+intercept), {'method':'monotone_logistic','fit_supported':True,'slope':slope,'intercept':intercept}

def probability_metrics(p,e):
    p=p.double().clamp(0,1); e=e.double(); bins=[]; ece=0.
    for i in range(10):
        mask=(p>=i/10)&((p<(i+1)/10) if i<9 else (p<=1))
        n=int(mask.sum())
        if n:
            conf=float(p[mask].mean()); freq=float(e[mask].mean()); ece+=n/len(p)*abs(conf-freq)
            bins.append({'bin':i,'n':n,'mean_probability':conf,'event_frequency':freq})
    return {'ece':ece,'nll':float(torch.nn.functional.binary_cross_entropy(p.clamp(1e-7,1-1e-7),e)),'reliability_bins':bins}

def diagnostics(model,train,cal,riskcal,test,ood,device,obb=False,ccd=False):
    torch.manual_seed(2026)
    tr=collect(model,DataLoader(torch.utils.data.Subset(train.dataset,range(min(2048,len(train.dataset)))),batch_size=train.batch_size),device); ca=collect(model,cal,device)
    detector=OODDetector().fit(tr[0]); threshold=conformal_quantile(detector.score(ca[0]),.05)
    # Empirical mixture weights and residual scale from calibration only.
    err=(ca[1]-ca[2][:,:,None]).norm(dim=-1).mean(-1)
    winner=err.argmin(-1); weights=torch.bincount(winner.flatten(),minlength=6).float()+1
    selected=ca[1].gather(2,winner[...,None,None,None].expand(-1,-1,1,F,2)).squeeze(2)
    scale=(selected-ca[2]).square().mean((0,1)).sqrt().clamp_min(.05)
    def raw(data):
        feat,mu,y,origin,learned=data
        logits=learned if hasattr(model,"mode_logits") else weights.log().expand(*mu.shape[:3]); sigma=scale.expand_as(mu)
        risk,energy,conditional_energy=collision_risk(logits,mu,sigma,origin,residuals=(ca[2]-selected).reshape(-1,F,2),obb=obb,ccd=ccd,return_details=True)
        actual=y+origin[:,:,None,:]
        i,j=torch.triu_indices(actual.shape[1],actual.shape[1],offset=1)
        if obb or ccd:
            h=path_headings(actual,origin)
            event=obb_overlap(actual[:,i],actual[:,j],h[:,i],h[:,j]).any(-1).any(-1).float()
            if ccd:
                event=swept_obb(actual[:,i],actual[:,j],h[:,i],h[:,j],origin[:,i],origin[:,j]).any(-1).any(-1).float()
        else:
            event=((actual[:,i]-actual[:,j]).norm(dim=-1)<2.5).any(-1).any(-1).float()
        return risk,event,energy,conditional_energy
    r,e,_,_=raw(collect(model,riskcal,device))
    prior=(e.sum()+1)/(len(e)+2)
    if int(e.sum()) < 10 or int((1-e).sum()) < 10:
        # Insufficient support: retain raw risk rather than fit unstable shrinkage.
        eligible=False
    else: eligible=True
    # Fit shrinkage on a separate calibration split, never on test.
    grid=torch.linspace(0,1,21)
    candidates=prior+grid[:,None]*(r-prior)
    blend=grid[(candidates-e).square().mean(1).argmin()] if eligible else torch.tensor(1.)
    calibrator, calibration_info=calibrate_probability(r,e)
    calibrated_cal=calibrator(r)
    # Select threshold only on calibration data; prioritize recall, then false alarms.
    candidates=torch.linspace(0,1,101)
    threshold_risk=.5
    if eligible:
        feasible=[]
        for th in candidates.tolist():
            met=risk_metrics(calibrated_cal,e,th)
            if met['recall']>=.95: feasible.append((met['false_positive_rate'],-th,th))
        if feasible: threshold_risk=min(feasible)[2]
    result={'risk_calibration' :{'n':len(e),'events':int(e.sum()),'prior':float(prior),'legacy_shrinkage_blend_not_applied':float(blend),'fit_supported':eligible,'decision_threshold':threshold_risk,'threshold_fitted_on_calibration':eligible,'probability_calibrator':calibration_info,'mode_probability_source':'learned per agent' if hasattr(model,'mode_logits') else 'global empirical'}}
    for name,loader in [('id',test),('ood',ood),('stress',DataLoader(Traffic(len(test.dataset),700000,stress=True),batch_size=test.batch_size))]:
        data=collect(model,loader,device); risk,event,energy,conditional_energy=raw(data)
        calibrated=calibrator(risk)
        result[name]={'ood_alert_rate':float((detector.score(data[0])>threshold).float().mean()),'raw_probability_metrics':probability_metrics(risk,event),'calibrated_probability_metrics':probability_metrics(calibrated,event),'raw_brier':float((risk-event).square().mean()),'brier':float((calibrated-event).square().mean()),'event_rate':float(event.mean()),'mean_risk':float(calibrated.mean()),'constant_brier':float((event-prior).square().mean()),'classification':risk_metrics(calibrated,event,threshold_risk),'n_scenes':len(event),'collision_scope':'all unordered agent pairs','event_count':int(event.sum()),'mean_expected_peak_energy_j':float(energy.mean()),'mean_conditional_peak_energy_j':float(conditional_energy[risk>0].mean()) if (risk>0).any() else None,'event_rate_ci95':wilson(int(event.sum()),len(event))}
    return result

def dashboard(report,path):
    body=''.join('<tr><th>'+html.escape(k)+'</th><td>'+html.escape(json.dumps(v,indent=2))+'</td></tr>' for k,v in report.items())
    with open(path,'w',encoding='utf-8') as f: f.write('<!doctype html><meta charset="utf-8"><title>DriveGuard evaluation</title><style>body{font:16px system-ui;max-width:900px;margin:40px auto;background:#101827;color:#eee}td,th{padding:14px;border-bottom:1px solid #536078;text-align:left;white-space:pre-wrap;vertical-align:top}</style><h1>DriveGuard | Research evaluation</h1><p>Synthetic data only. Not a driving safety system.</p><table>'+body+'</table>')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--train',type=int,default=1024)
    parser.add_argument('--eval',type=int,default=128)
    parser.add_argument('--risk-cal',type=int,default=512)
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--seed',type=int,default=44)
    parser.add_argument('--temporal',action='store_true')
    parser.add_argument('--spline',action='store_true')
    parser.add_argument('--probabilistic',action='store_true')
    parser.add_argument('--deviation',action='store_true',help='Enable historical deviation features (requires --tcn)')
    parser.add_argument('--risk-attention',action='store_true')
    parser.add_argument('--tcn',action='store_true',help='Use causal residual TCN instead of GRU')
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--patience',type=int,default=10)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--output',default='driveguard_results')
    parser.add_argument('--svd-rank',type=int,default=0)
    parser.add_argument('--proposals',action='store_true')
    parser.add_argument('--coverage',action='store_true')
    parser.add_argument('--ccd',action='store_true',help='Continuous translation SAT with fixed heading per interval')
    parser.add_argument('--obb',action='store_true',help='Use oriented rectangle collision geometry')
    parser.add_argument('--cache-scenes',action='store_true',help='Cache deterministic training and evaluation scenes in CPU RAM')
    parser.add_argument('--aligned-loss',action='store_true',help='Experimental stage 117 loss; disabled by default')
    args=parser.parse_args()
    if args.coverage and not args.proposals: parser.error('--coverage requires --proposals')
    if args.proposals and not args.svd_rank: parser.error('--proposals requires --svd-rank')
    if args.svd_rank: args.tcn=True
    if args.tcn: args.probabilistic=True
    if not (0<args.train<100000 and 0<args.eval<100000 and args.epochs>0 and args.batch>0): parser.error('Invalid sizes')
    torch.set_num_threads(2); torch.manual_seed(args.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.output,exist_ok=True)
    train=Traffic(args.train,100000); val=DataLoader(Traffic(args.eval,200000),batch_size=args.batch); cal=DataLoader(Traffic(args.eval,300000),batch_size=args.batch); test=DataLoader(Traffic(args.eval,400000),batch_size=args.batch)
    if args.cache_scenes:
        train=CachedTraffic(train)
        val,cal,test=(DataLoader(CachedTraffic(loader.dataset),batch_size=args.batch) for loader in (val,cal,test))
        print('Cached scene storage MiB:',(train.storage_bytes+sum(loader.dataset.storage_bytes for loader in (val,cal,test)))/2**20,flush=True)
    model=(ProposalResidual(args.svd_rank) if args.proposals else SVDResidual(args.svd_rank) if args.svd_rank else TCNProbabilistic() if args.tcn else ProbabilisticDiverse() if args.probabilistic else SplineDiverse() if args.spline else TemporalDiverse() if args.temporal else Diverse()).to(device)
    if args.proposals: model.coverage_enabled=args.coverage
    if args.deviation and not args.tcn: parser.error("--deviation requires --tcn")
    if args.risk_attention and not args.tcn: parser.error("--risk-attention requires --tcn")
    if args.tcn: model.deviation_enabled=args.deviation; model.risk_attention_enabled=args.risk_attention
    if args.svd_rank and not args.resume:
        print("SVD training explained variance:",model.fit_basis(DataLoader(train,batch_size=args.batch),device),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=args.patience); best=float('inf'); history=[]
    path=os.path.join(args.output,'best.pt')
    start=0; checkpoint=os.path.join(args.output,'checkpoint.pt')
    if args.resume:
        state=torch.load(checkpoint,map_location=device,weights_only=True); model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); start=state['epoch']; best=state['best']; history=state['history']; scheduler.load_state_dict(state['scheduler'])
    train_loader=DataLoader(train,batch_size=args.batch,shuffle=True,generator=torch.Generator())
    for epoch in range(start,args.epochs):
        train_loader.generator.manual_seed(args.seed+epoch)
        model.train()
        for x,y,m,_ in train_loader:
            x,y,m=x.to(device),y.to(device),m.to(device); opt.zero_grad(set_to_none=True); mu,learned=model.predict_candidates(x,m) if args.proposals else model.predict_both(x,m) if args.probabilistic else (model(x,m),None); err=(mu-y[:,:,None]).norm(dim=-1); loss=err.mean(-1).amin(-1).mean()+.2*err[...,-1].amin(-1).mean(); 
            if args.proposals and args.aligned_loss:
                # Align candidate training with the six-path inference budget.
                idx,_=coverage_select(mu,learned) if args.coverage else (learned.topk(6,dim=-1).indices,None)
                selected=err.gather(2,idx[...,None].expand(-1,-1,-1,F))
                loss=loss+.5*(selected.mean(-1).amin(-1).mean()+.2*selected[...,-1].amin(-1).mean())
                quality=(err.mean(-1)+.2*err[...,-1]).detach()
                target=(-quality/.5).softmax(-1)
                loss=loss-.1*(target*learned.log_softmax(-1)).sum(-1).mean()
            elif args.probabilistic:
                winner=err.mean(-1).detach().argmin(-1)
                loss=loss+.1*nn.functional.cross_entropy(learned.reshape(-1,learned.shape[-1]),winner.reshape(-1))
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step()
        metrics=evaluate(model,val,device); scheduler.step(metrics['miss_rate']); metrics['lr']=opt.param_groups[0]['lr']; history.append(metrics); print(epoch+1,metrics,flush=True)
        if metrics['miss_rate']<best:
            best=metrics['miss_rate']; torch.save(model.state_dict(),path+'.tmp'); os.replace(path+'.tmp',path)
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch+1,best=best,history=history),checkpoint+'.tmp'); os.replace(checkpoint+'.tmp',checkpoint)
    model.load_state_dict(torch.load(path,map_location=device,weights_only=True)); model.eval()
    def scores(loader):
        with torch.no_grad(): return torch.cat([scene_scores(model(x.to(device),m.to(device)),y.to(device)).cpu() for x,y,m,_ in loader])
    q=conformal_quantile(scores(cal)); coverage=float((scores(test)<=q).float().mean())
    report=dict(device=device,config=vars(args),history=history,constant_velocity=evaluate(None,test,device),physics=evaluate(PhysicsSix().to(device),test,device),model=evaluate(model,test,device),scene_coverage=coverage,conformal_radius_m=q if math.isfinite(q) else None)
    agent_scores=lambda loader: torch.cat([(prediction(model,x.to(device),m.to(device))-y.to(device)[:,:,None]).norm(dim=-1).amax(-1).amin(-1).cpu().flatten() for x,y,m,_ in loader])
    with torch.no_grad():
        aq=conformal_quantile(agent_scores(cal).reshape(-1,6)[:,0]); report["agent_radius_m"]=aq if math.isfinite(aq) else None; report["agent_coverage"]=float((agent_scores(test).reshape(-1,6)[:,0]<=aq).float().mean()); report["agent_calibration_scope"]="fixed agent index 0, independent scenes"
    report['adaptive_scene_calibration']=adaptive_scene_report(model,cal,test,device)
    report['inference_performance']=performance(model,test,device); report['parameter_count']=sum(p.numel() for p in model.parameters()); report['selection_metric']='validation miss_rate'; report['diagnostics']=diagnostics(model,DataLoader(train,batch_size=args.batch),cal,DataLoader(torch.utils.data.ConcatDataset([Traffic(args.risk_cal,600000),Traffic(args.risk_cal,800000,stress=True)]),batch_size=args.batch),test,DataLoader(Traffic(args.eval,500000,True),batch_size=args.batch),device,obb=args.obb,ccd=args.ccd)
    with open(os.path.join(args.output,'README.md'),'w',encoding='utf-8') as f: f.write('# DriveGuard AI\n\nResearch prototype for multimodal trajectory forecasting.\n\n## Run\n`python DriveGuard_Integrated_v19.py --tcn --epochs 10 --train 1024 --eval 128`\n\nRequires Python 3.10+ and PyTorch. Synthetic two-lane scenes include randomized spacing, lane-change timing, braking and observation noise. Independent train, validation, calibration, risk calibration and test splits. Metrics and HTML dashboard are generated locally. Not validated for real driving.\n\n## References (inspiration, not reproductions)\n- Motion Transformer: https://arxiv.org/abs/2209.13508\n- Safe Planning with Conformal Prediction: https://arxiv.org/abs/2210.10254\n')
    report['limitations']=['Stress test is a separate synthetic distribution; risk calibration uses a nominal/stress mixture; prevalence may differ from deployment', 'Synthetic two-lane traffic only', 'Independent agent sampling; optional continuous translation checks with fixed interval headings; OBB uses assumed 4.5 x 1.8 m dimensions and inferred headings' , 'Optional GRU and agent attention; not a full Transformer', 'Risk covers all unordered agent pairs; independent agent sampling is an approximation', 'Timing excludes data loading and risk Monte Carlo', 'No real-world safety guarantee']
    dashboard(report,os.path.join(args.output,'dashboard.html'))
    with open(os.path.join(args.output,'metrics.json'),'w') as f: json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
