from pathlib import Path
import torch
from policy import Policy

def network(config):
    return Policy(snp_bins=config.get("snp_bins", False), snp_mix=config.get("snp_mix", 0.5),
                  split_scale=config.get("split_scale",1.),**{k:config[k] for k in ('width','depth','flow','pair_features','amp',
                                           'mutation_base','flow_prior')})

def read_checkpoint(path):
    # Only tensors and built-in types are serialized.
    return torch.load(Path(path),map_location='cpu',weights_only=True)

def load_policy(path,device='cpu'):
    d=read_checkpoint(path)
    model=network(d['config'])
    model.load_state_dict(d['model'])
    return model.to(device).eval(),d['config']
