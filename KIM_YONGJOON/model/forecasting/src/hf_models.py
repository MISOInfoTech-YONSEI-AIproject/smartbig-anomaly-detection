"""Small HF architectures; these are trained locally, not transferred IBM weights."""
import torch
from transformers import PatchTSMixerConfig,PatchTSMixerForPrediction,PatchTSTConfig,PatchTSTForPrediction

def create(name):
    common=dict(context_length=30,num_input_channels=26,patch_length=5,patch_stride=5,
                prediction_length=1,prediction_channel_indices=[0],d_model=32,scaling=None,loss='mse')
    if name=='patchtsmixer':
        config=PatchTSMixerConfig(**common,num_layers=2,expansion_factor=2,dropout=0.1,
                                 head_dropout=0.1,mode='mix_channel',norm_mlp='LayerNorm')
        return PatchTSMixerForPrediction(config)
    if name=='patchtst':
        config=PatchTSTConfig(**common,num_hidden_layers=2,num_attention_heads=4,ffn_dim=64,
                             attention_dropout=0.1,ff_dropout=0.1,head_dropout=0.1,
                             norm_type='layernorm',channel_attention=True)
        return PatchTSTForPrediction(config)
    raise ValueError(name)

def forward(model,name,values,mask):
    if values.ndim!=3 or values.shape[1:]!=(30,13) or mask.shape!=values.shape:
        raise ValueError('Expected values and mask [batch,30,13]')
    if not torch.isfinite(values[mask]).all():raise ValueError('Observed values must be finite')
    clean=torch.where(mask,values,torch.zeros_like(values))
    # Explicit flags are necessary: the HF observed-mask argument alone is not
    # a general missing-value attention mask, particularly with scaling disabled.
    augmented=torch.cat([clean,mask.to(values.dtype)],dim=-1)
    observed=torch.cat([mask,torch.ones_like(mask)],dim=-1)
    kw={'observed_mask':observed} if name=='patchtsmixer' else {'past_observed_mask':observed}
    result=model(past_values=augmented,**kw)
    return result.prediction_outputs[:,0,0]

def load(name,path):
    if name not in {'patchtsmixer','patchtst'}:
        raise ValueError('This inference adapter supports PatchTSMixer and PatchTST only')
    cls=PatchTSMixerForPrediction if name=='patchtsmixer' else PatchTSTForPrediction
    return cls.from_pretrained(path,local_files_only=True)
