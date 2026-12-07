"""Synthetic prior and matched clock forecasters. All observations are prefix features."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / 'weights'
QUANTILES = np.arange(.05, 1, .05)
D = 32
N_DONOR = 4
TREF = 10000.


def prior_batch(rng, size):
    """One query and four historical curves share a population, with independent speeds."""
    b, k, n = size, N_DONOR + 1, 81
    shape = (b, k, 1)
    x = np.linspace(0., 1., n)[None, None, :]
    u = np.exp(rng.uniform(-3, 2.1, (b, 1, 1)))
    exponent = rng.uniform(.35, 2.65, (b, 1, 1)) + rng.normal(0, .32, shape)
    slope = rng.uniform(-1.1, 1.4, (b, 1, 1)) + rng.normal(0,.24,shape)
    centre = rng.uniform(.38,.93,(b,1,1)) + rng.normal(0,.045,shape)
    jump = rng.exponential(1.4,(b,1,1)) * (rng.random((b,1,1)) < .45)
    jump = jump * np.exp(rng.normal(0,.38,shape))
    recovery = rng.uniform(.5,2.5,(b,1,1)) * (rng.random((b,1,1)) < .29)
    event = rng.uniform(.12,.87,(b,1,1)) + rng.normal(0,.065,shape)
    width = rng.uniform(.03,.13,(b,1,1))
    # Log slowness contains a power-law term, an accelerating transition and a delay.
    slow = -exponent*np.log1p(x/(u+.035)) - slope*x
    slow -= jump/(1+np.exp(-(x-centre)/.035))
    slow += recovery*np.exp(-.5*((x-event)/width)**2)
    v = np.exp(slow)
    integral = np.concatenate([np.zeros(shape),np.cumsum((v[:,:,:-1]+v[:,:,1:])*.5,axis=2)],axis=2)
    integral /= integral[:,:,-1:]
    frac = rng.uniform(.035,.95,(b,1,1))
    midfrac = frac*rng.uniform(.15,.86,(b,1,1))
    three = rng.random((b,1))>.4
    def at(z):
        pos = np.broadcast_to(z*(n-1),shape)
        left = pos.astype(int)
        return (np.take_along_axis(integral,left,2)*(1-(pos-left))+
                np.take_along_axis(integral,left+1,2)*(pos-left))[:,:,0]
    # Log-uniform time scale spans four decades before independent subject scatter.
    total = np.exp(rng.uniform(np.log(90),np.log(900000),(b,1))+rng.normal(0,1.1,(b,k)))
    tm, tl = at(midfrac)*total, at(frac)*total
    # Measurement scatter acts on positive interval lengths. Their ordering is preserved.
    sd = rng.uniform(.006,.23,(b,1))
    dt1 = tm*np.exp(rng.normal(size=(b,k))*sd)
    dt2 = (tl-tm)*np.exp(rng.normal(size=(b,k))*sd)
    elapsed = dt1+dt2
    future = (total-tl)*np.exp(rng.normal(size=(b,k))*sd)
    z = np.zeros((b,k,8),np.float32)
    z[:,:,0] = np.log1p(u[:,:,0])
    z[:,:,1] = np.where(three,midfrac[:,:,0],-1)
    z[:,:,2] = frac[:,:,0]
    z[:,:,3] = np.where(three,dt1/elapsed,-1)
    z[:,:,4] = np.log(elapsed/TREF)
    z[:,:,5] = np.log(future/TREF)
    z[:,:,6] = 1
    z[:,0,7] = 1
    return z, rng.integers(0,k,size=b)


def encode(z, counts, mode):
    x = z.copy()
    scale = np.zeros(len(x),np.float32)
    if mode.startswith('quot') or mode == 'no_fleet':
        scale = x[:,0,4].copy()
        x[:,:,5] -= x[:,:,4]
        x[:,:,4] = 0
    y = x[:,0,5].copy()
    x[:,0,5] = 0
    if mode == 'no_fleet':
        counts = np.zeros(len(x),int)
    valid = np.arange(x.shape[1])[None,:] <= np.asarray(counts)[:,None]
    x[~valid] = 0
    return x, valid, y, scale


class ContextNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(8,D),nn.GELU(),nn.Linear(D,D))
        block = nn.TransformerEncoderLayer(D,4,2*D,dropout=0.,batch_first=True,activation='gelu',norm_first=False)
        self.encoder = nn.TransformerEncoder(block,2,enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(D),nn.Linear(D,D),nn.GELU(),nn.Linear(D,3))

    def forward(self,x,valid):
        return self.head(self.encoder(self.stem(x),src_key_padding_mask=~valid)[:,0])


class PatchModel(nn.Module):
    """Hugging Face PatchTST with a one-channel inverse-clock prefix plus static covariates."""
    def __init__(self):
        super().__init__()
        from transformers import PatchTSTConfig, PatchTSTModel
        cfg = PatchTSTConfig(num_input_channels=1,context_length=16,patch_length=4,patch_stride=2,
                             d_model=D,num_attention_heads=4,num_hidden_layers=2,ffn_dim=2*D,
                             dropout=0.,attention_dropout=0.,scaling=None,norm_type='layernorm',
                             pre_norm=True,do_mask_input=False)
        self.encoder = PatchTSTModel(cfg)
        self.head = nn.Sequential(nn.Linear(D+16,48),nn.GELU(),nn.Linear(48,3))

    def forward(self,x,valid):
        q=x[:,0]
        t=torch.linspace(0,1,16,device=x.device)[None,:]
        mid=torch.where(q[:,1]>0,q[:,1]/q[:,2].clamp_min(.001),.5).clamp(.001,.999)[:,None]
        obs=torch.where(q[:,3]>=0,q[:,3],.5)[:,None]
        series=torch.where(t<=mid,t/mid*obs,obs+(1-obs)*(t-mid)/(1-mid))
        series=torch.log1p(series*torch.exp(q[:,4:5]))
        h=self.encoder(past_values=series.unsqueeze(-1)).last_hidden_state[:,0].mean(1)
        donor=(x[:,1:]*valid[:,1:,None]).sum(1)/valid[:,1:].sum(1,keepdim=True).clamp_min(1)
        return self.head(torch.cat((h,q,donor),dim=-1))


class PhysicsNet(nn.Module):
    """Collocation PINN for the log of a positive inverse growth rate."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))

    def forward(self,x,u):
        return self.net(torch.stack((x,torch.log1p(u)),dim=-1)).squeeze(-1)


def distribution(head):
    probs=torch.as_tensor(QUANTILES,device=head.device,dtype=head.dtype)
    normal=torch.erfinv(probs*2-1)*2**.5
    widths=F.softplus(head[:,1:])+0.025
    return head[:,:1]+normal*torch.where(normal<0,widths[:,:1],widths[:,1:])


def quantile_loss(head,y,tail):
    pred=distribution(head)
    p=torch.as_tensor(QUANTILES,device=y.device,dtype=y.dtype)
    diff=y[:,None]-pred
    weights=torch.where(p<=.15,2.,1.) if tail else torch.ones_like(p)
    return (torch.maximum(p*diff,(p-1)*diff)*weights).mean()/weights.mean()

