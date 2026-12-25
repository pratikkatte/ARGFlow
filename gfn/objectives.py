"""Balance losses over chronological paths with unit backward probability."""
import torch


def subtb(delta,valid,lam):
    """All segments with geometric weights, O(B T log T) time, O(B T) storage.

    FFT of a one-sided kernel sums earlier residual prefixes. No circular wrap.
    Each row is normalized by its own sum of weights.
    """
    if not 0<=lam<=1: raise ValueError('lambda must lie in [0,1]')
    if lam==0: return delta.square().sum(1)/valid.sum(1)
    b,t=delta.shape
    x=torch.cat([delta.new_zeros(b,1),delta.cumsum(1)],1)
    mask=torch.cat([valid.new_ones(b,1),valid],1).double()
    x=x*mask
    size=1 << (2*t).bit_length()
    powers=lam**torch.arange(t,dtype=torch.float64,device=x.device)
    kernel=torch.cat([powers.new_zeros(1),powers])
    spectrum=torch.fft.rfft(x,n=size)*torch.fft.rfft(kernel,n=size)
    previous=torch.fft.irfft(spectrum,n=size)[:,:t+1]
    w=kernel.cumsum(0)
    mass=(w*mask).sum(1)
    # weights at each boundary as left and right endpoints
    rem=(valid.sum(1,keepdim=True)-torch.arange(t+1,device=x.device)).clamp_min(0)
    return ((x.square()*(w+w[rem])).sum(1)-2*(x*previous).sum(1)).clamp_min(0)/mass


def objective(logq,logk,potential,valid,kind,lam=.9,tb_weight=.25,groups=None):
    """Inputs [batch,time] with one V per pre-action state. Returns a scalar."""
    padding=~valid
    q=logq.double().masked_fill(padding,0.)
    ratio=q-logk.double().masked_fill(padding,0.)
    if kind=='VI':
        # Independent on-policy draws. Leave-one-out baselines exclude own sample.
        signal=ratio.sum(1).detach()
        if groups is None: groups=torch.zeros(len(q),device=q.device,dtype=torch.long)
        totals=torch.zeros_like(signal).index_add_(0,groups,signal)[groups]
        count=torch.zeros_like(signal).index_add_(0,groups,torch.ones_like(signal))[groups]
        base=(totals-signal)/(count-1).clamp_min(1)
        return ((signal-base)*q.sum(1)).mean()
    v=potential.double().masked_fill(padding,0.)
    if kind in ('TB','Hybrid'):
        tb=(v[:,0]+ratio.sum(1)).square()
        if kind=='TB': return tb.mean()
    if kind not in ('DB','SubTB','Hybrid'): raise ValueError(kind)
    delta=ratio+v-torch.cat([v[:,1:],torch.zeros_like(v[:,:1])],1)
    result=subtb(delta,valid,0 if kind=='DB' else lam)
    if kind=='Hybrid': result=result+tb_weight*tb
    return result.mean()
