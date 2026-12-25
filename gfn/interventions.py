"""Auxiliary losses for E5.2. No history or label from evaluation is used."""
import torch

def consistency_penalty(logk, potential, valid):
    """Penalize implied probabilities above 1 on sampled edges, including terminal edges."""
    v=potential.double().masked_fill(~valid,0.)
    nxt=torch.cat((v[:,1:],torch.zeros_like(v[:,:1])),1)
    excess=(logk.double()+nxt-v).masked_fill(~valid,0.).clamp_min(0.)
    return excess.square().sum(1).mean()

def weighted_policy(logq, logk, valid):
    """Self-normalized, detached trajectory weights from the current on-policy batch."""
    q=logq.double().masked_fill(~valid,0.).sum(1)
    reward=logk.double().masked_fill(~valid,0.).sum(1)
    weights=(reward-q).detach().softmax(0)
    return -torch.sum(weights*q), weights
