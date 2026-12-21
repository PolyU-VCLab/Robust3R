"""Confidence-gated geometry feedback and RGB decoding."""

import torch
import torch.nn.functional as F

from robust3r.modules.spark_pi3_shared_encoder import Pi3ToSparkLatentFeedback, decode_spark_latent


class RGBHead(Pi3ToSparkLatentFeedback):
    def __init__(self, dim, hidden):
        super().__init__(geometry_dim=dim, hidden_dim=hidden, gate_mode="fixed", gate_init=1)

    def forward(self,base,features,grid,gate):
        assert tuple(features.shape[1:4])==tuple(grid)
        assert features.shape[-1]==self.geometry_dim
        assert gate.shape==(base.shape[0],1,*base.shape[2:])
        delta=self.output_projection(self.activation(self.input_projection(self.norm(features.float()))))
        delta=F.interpolate(delta.permute(0,4,1,2,3),size=base.shape[2:],mode='trilinear',align_corners=False)
        return base.float()+gate.detach().float()*delta


@torch.no_grad()
def confidence_gate(logits,base,rect,temporal_ratio=4):
    """Pool only real content; causal VAE bins are [0], [1..4], [5..8], ... .

    A bin partially supported by real frames uses only those frames. Bins
    containing only Spark's repeated tail receive zero. This is an explicit
    pooling convention for the gate, not an exact VAE receptive-field claim.
    """
    assert logits.ndim==5 and logits.shape[-1]==1 and temporal_ratio==4
    b,n,h,w,_=logits.shape
    assert b==base.shape[0]
    rects=rect if isinstance(rect,list) else [rect]*b
    mask=logits.new_zeros((b,n,1,h,w),dtype=torch.float32)
    for i,r in enumerate(rects):
        y,x,hh,ww=[int(r[k]) for k in ['top','left','height','width']]
        assert 0<=y<y+hh<=h and 0<=x<x+ww<=w
        mask[i,:,:,y:y+hh,x:x+ww]=1
    conf=logits.detach().float().permute(0,1,4,2,3).sigmoid()
    assert torch.isfinite(conf).all()
    target_hw=base.shape[-2:]
    numerator=F.interpolate((conf*mask).reshape(b*n,1,h,w),size=target_hw,mode='area').reshape(b,n,1,*target_hw)
    denominator=F.interpolate(mask.reshape(b*n,1,h,w),size=target_hw,mode='area').reshape(b,n,1,*target_hw)
    gates=[];supports=[];bins=[]
    for t in range(base.shape[2]):
        start,stop=(0,1) if t==0 else (1+(t-1)*temporal_ratio,min(1+t*temporal_ratio,n))
        bins.append([start,max(start,stop)])
        if start>=n:
            gates.append(torch.zeros_like(numerator[:,0]));supports.append(torch.zeros_like(denominator[:,0],dtype=torch.bool))
        else:
            den=denominator[:,start:stop].sum(1)
            gates.append(torch.where(den>0,numerator[:,start:stop].sum(1)/den.clamp_min(1e-12),0))
            supports.append(den>0)
    gate=torch.stack(gates,dim=2).clamp(0,1).detach()
    support=torch.stack(supports,dim=2)
    values=gate[support]
    assert values.numel() and torch.isfinite(gate).all()
    q=torch.quantile(values,values.new_tensor([.05,.5,.95]))
    stats=dict(mean=float(values.mean()),p05=float(q[0]),p50=float(q[1]),p95=float(q[2]),
               below_0_05=float((values<.05).float().mean()),above_0_95=float((values>.95).float().mean()),
               valid_fraction=float(support.float().mean()),temporal_bins=bins)
    return gate,stats


@torch.no_grad()
def extract(wrapper,images,config,seed,rect,valid_frames=None,*,s3_features_only=False):
    model=wrapper.model;batch,frames,_,height,width=images.shape
    assert config['source'] in {'camera','point','spark'} and model.feedback is None
    calls=[]
    hook=model.geometry.register_forward_hook(lambda *unused:calls.append(1))
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed);torch.cuda.manual_seed(seed)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=model(
                    images, wrapper.empty_prompt, include_depth=True,
                    return_rgb_features=config['source']=='spark', s3_features_only=s3_features_only,
                )
    finally:
        hook.remove()
    assert len(calls)==1,'S3 must not re-enter S2 geometry'
    base=out['base_restored_latent'].detach()
    padded_frames=1 if frames==1 else ((frames-1+7)//8)*8+1
    ratio=int(model.pipe.vae.config.temporal_compression_ratio)
    assert ratio==4 and base.shape[2]==(padded_frames-1)//ratio+1
    patch=int(model.geometry.pi3.patch_size);ph,pw=height//patch,width//patch
    if config['source']=='spark':
        feature_key='spark_transformer_feature'
        source_grid=tuple(out['spark_feature_grid'])
        features=out[feature_key].reshape(batch,*source_grid,-1)
        features=features[:,:out['spark_valid_hidden_frames']].detach()
        feature_grid=tuple(features.shape[1:4])
    else:
        feature_key='decoder_hidden' if config['source']=='camera' else 'point_decoder_hidden'
        features=out[feature_key][:,int(model.geometry.pi3.patch_start_idx):]
        assert features.shape[1]==ph*pw
        features=features.reshape(batch,frames,ph,pw,features.shape[-1]).detach()
        feature_grid=(frames,ph,pw)
    valid_frames=frames if valid_frames is None else int(valid_frames)
    assert 1<=valid_frames<=frames
    gate,stats=confidence_gate(out['conf'][:,:valid_frames],base,rect,ratio)
    stats.update(mode=config['gate'],s2_calls=1,feature_source=feature_key)
    if config['gate']=='off':gate=torch.ones_like(gate)
    elif config['gate']!='confidence':raise ValueError(config['gate'])
    return base,features,feature_grid,gate,stats,out


def decode(wrapper,z,frames=9):
    return decode_spark_latent(wrapper.model.pipe.vae,z.to(wrapper.model.pipe.vae.dtype))[:,:,:frames].permute(0,2,1,3,4)
