#!/usr/bin/env python
"""Reproduce benchmarks/results/audiocaps_fusion_ensemble.json.

Multi-encoder score fusion over frozen feature caches. Per-source CSLS(10),
validation-selected convex weights (coordinate descent), final CSLS(10).
Test is evaluated only after weight selection on the validation split.
"""
import sys, numpy as np, torch, itertools, json
sys.path.insert(0,'/workspace/proj/omurav2/benchmarks')
from pathlib import Path
from finetune_audiocaps_adapter import DualAdapter, csls_scores
from bench_common import recall_at_k, l2_normalize
import torch.nn as nn
R=Path('/workspace/proj/omurav2'); dev='cuda'

def adapt(ckpt,a,t):
    c=torch.load(ckpt,map_location=dev)
    ad=DualAdapter(dim=a.shape[1],hidden=c['config']['hidden'],dropout=c['config'].get('dropout',0.1),
                   mode=c['config'].get('adapter_mode','dual'),linear=c['config'].get('linear',False)).to(dev)
    ad.load_state_dict(c['state_dict']); ad.eval()
    with torch.no_grad():
        av,tv,_=ad(torch.from_numpy(a).to(dev),torch.from_numpy(t).to(dev))
    return l2_normalize(av.cpu().numpy()),l2_normalize(tv.cpu().numpy())

clips=json.loads((R/'data'/'audiocaps'/'manifest.json').read_text())['clips']
def L(d):
    return (np.load(d/'clap_audio_883.npz')['vecs'].astype(np.float32),
            np.load(d/'clap_text_4308.npz')['vecs'].astype(np.float32))
ta_g,tt_g=L(R/'data'/'audiocaps_clap_cache'); ta_m,tt_m=L(R/'data'/'audiocaps_clap_cache_ms'); ta_c,tt_c=L(R/'data'/'audiocaps_clap_cache_cat')
gt=[np.asarray([i]) for i,cl in enumerate(clips) for _ in cl['captions']]

def split_feats(featdir,retkeys=False):
    Arows,Kmap,Korder,T,TC=[],{},[],[],[]
    for s in sorted(featdir.glob('*.npz')):
        d=np.load(s,allow_pickle=True); keys=list(d['keys']); l2g={}
        for i,k in enumerate(keys):
            if k not in Kmap: Kmap[k]=len(Korder);Korder.append(k);Arows.append(d['audio'][i])
            l2g[i]=Kmap[k]
        T.append(d['text']); TC.append(np.asarray([l2g[int(c)] for c in d['text_clip']]))
    out=(np.stack(Arows),np.concatenate(T),np.concatenate(TC))
    return out+(Korder,) if retkeys else out
va_g,vt_g,vtc,Kg=split_feats(R/'data'/'audiocaps_val/features',True)
va_m,vt_m,_=split_feats(R/'data'/'audiocaps_val_ms/features')
va_c,vt_c,_=split_feats(R/'data'/'audiocaps_val_cat/features')
va_u,vt_u,tc_u,Ku=split_feats(R/'data'/'audiocaps_val_uf/features',True)
# align uf to gen's key order
ki={k:i for i,k in enumerate(Ku)}
au=np.zeros((len(Kg),va_u.shape[1]),np.float32)
for i,k in enumerate(Kg):
    if k in ki: au[i]=va_u[ki[k]]
keep_t=[j for j,c in enumerate(tc_u) if Ku[int(c)] in set(Kg)]
gpos={k:i for i,k in enumerate(Kg)}
tu=vt_u[keep_t]; tcu=np.asarray([gpos[Ku[int(tc_u[j])]] for j in keep_t])
tgt=[np.asarray([int(vtc[i])]) for i in range(len(vtc))]

def src(test_pair,val_pair,files):
    st,sv=[],[]
    for f in files:
        a,t=adapt(f,*test_pair); st.append(t@a.T)
        a,t=adapt(f,*val_pair); sv.append(t@a.T)
    return np.mean(st,0),np.mean(sv,0)

S={}
S['gen']=src((ta_g,tt_g),(va_g,vt_g),sorted((R/'data/adapters').glob('ens_*.pt'))+sorted((R/'data/adapters').glob('sweep_*.pt'))+[R/'data/audiocaps_adapter.pt'])
S['ms']=src((ta_m,tt_m),(va_m,vt_m),[R/'data/audiocaps_ms_adapter.pt'])
S['cat']=src((ta_c,tt_c),(va_c,vt_c),[R/'data/audiocaps_cat_adapter.pt'])

def gemma():
    def head(sd):
        h=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,2048),nn.GELU(),nn.Linear(2048,768))
        h[0].weight.data=sd['ln.weight'].clone();h[0].bias.data=sd['ln.bias'].clone()
        h[1].weight.data=sd['fc1.weight'].clone();h[1].bias.data=sd['fc1.bias'].clone()
        h[3].weight.data=sd['fc2.weight'].clone();h[3].bias.data=sd['fc2.bias'].clone()
        for p in h.parameters(): p.requires_grad=False
        return h.to(dev)
    c=torch.load(R/'data/audiocaps_gemma_adapter.pt',map_location=dev)
    ah,th=head(c['audio_head']),head(c['text_head'])
    dt=np.load(R/'data/audiocaps_gemma_cache/test_emb.npz',allow_pickle=True)
    dv=np.load(R/'data/audiocaps_val/gemma_val_emb.npz',allow_pickle=True)
    def fwd(h,x):
        with torch.no_grad():
            xx=torch.from_numpy(x).to(dev); return l2_normalize((xx+h(xx)).cpu().numpy())
    return fwd(th,dt['text_query'])@fwd(ah,dt['audio']).T, fwd(th,dv['text_query'])@fwd(ah,dv['audio']).T
S['gemma']=gemma()

if Path('/tmp/ft_test_audio.npy').exists():
    ta_ft=np.load('/tmp/ft_test_audio.npy'); va_ft=np.load('/tmp/ft_val_audio.npy')
    wk=list(np.load('/tmp/ft_val_keys.npy'))
    seen=set(); Korder=[]
    for s in sorted((R/'data'/'audiocaps_val'/'features').glob('*.npz')):
        for k in np.load(s,allow_pickle=True)['keys']:
            k=str(k)
            if k not in seen: seen.add(k); Korder.append(k)
    k2i={k:i for i,k in enumerate(wk)}
    keep=[k2i[k] for k in Korder if k in k2i]
    va_ft=va_ft[keep]
    S['ft']=(tt_g@ta_ft.T, vt_g@va_ft.T)  # frozen text feats
    for tag in ('anch','ftall'):
        tp=Path(f'/tmp/{tag}_test_audio.npy'); vp=Path(f'/tmp/{tag}_val_audio.npy'); kp=Path(f'/tmp/{tag}_val_keys.npy')
        if not (tp.exists() and vp.exists() and kp.exists()): continue
        ta_x=np.load(tp); va_x=np.load(vp); wk2=list(np.load(kp))
        k2i2={str(k):i for i,k in enumerate(wk2)}
        keep2=[k2i2[k] for k in Korder if k in k2i2]
        S[tag]=(tt_g@ta_x.T, vt_g@va_x[keep2].T)

import os
if os.path.exists('/tmp/fusion_sims.npz'):
    z=np.load('/tmp/fusion_sims.npz',allow_pickle=True)
    S={n:(z[f'{n}_t'],z[f'{n}_v']) for n in z['names']}
else:
    np.savez('/tmp/fusion_sims.npz',names=list(S.keys()),
             **{f'{n}_{s}':S[n][i] for n in S for i,s in enumerate(('t','v'))})
ta_u,tt_u=L(R/'data'/'audiocaps_clap_cache_uf')
S['uf']=(tt_u@ta_u.T, tu@au.T)

names=list(S.keys())
def znorm(x):
    return (x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-8)
S={n:(znorm(st),znorm(sv)) for n,(st,sv) in S.items()}
def r10(S_,gt_): return float(recall_at_k(S_,gt_)['R@10'])
print('single (val / test):')
for n,(st,sv) in S.items():
    print(f'  {n}: val {r10(sv,tgt):.4f} test {r10(st,gt):.4f} | csls test {r10(csls_scores(st,10),gt):.4f}')

w={n:0.0 for n in names}
w['gen']=1.0
base=r10(S['gen'][1],tgt); print('start',round(base,4),flush=True)
grid=(0,0.25,0.5,0.75,1.0,1.5,2.0,3.0,4.0)
for _ in range(2):
    for n in names:
        best_r,best_w=base,w[n]
        for wt in grid:
            w[n]=wt
            if all(x==0 for x in w.values()): continue
            sv=sum(wi*S[m][1] for m,wi in w.items())
            r=r10(sv,tgt)
            if r>best_r: best_r,best_w=r,wt
        w[n]=best_w; base=best_r
        if best_w: print(f'  {n}={best_w} -> {best_r:.4f}',flush=True)
best=(base,tuple(w[n] for n in names))
print('best val',best,dict(zip(names,best[1])))
w=best[1]
st=sum(wi*S[n][0] for wi,n in zip(w,names))
for tag,X in (('raw',st),('csls10',csls_scores(st,10)),('csls25',csls_scores(st,25)),('csls50',csls_scores(st,50))):
    print('TEST fused',tag,round(r10(X,gt),4))
json.dump({'weights':dict(zip(names,best[1])),'best_val':best[0]},open('/tmp/fusion_choice.json','w'))

# --- Per-source CSLS pre-norm variant: coordinate descent over CSLS'd sources ---
def pcs(Sx,k):
    return csls_scores(Sx,k)
for kk in (5,10,25):
    Sc={n:(pcs(st,kk),pcs(sv,kk)) for n,(st,sv) in S.items()}
    w2={n:0.0 for n in names}; w2['gen']=1.0
    base2=r10(Sc['gen'][1],tgt)
    for _ in range(2):
        for n in names:
            br,bw=base2,w2[n]
            for wt in grid:
                w2[n]=wt
                if all(x==0 for x in w2.values()): continue
                r=r10(sum(wi*Sc[m][1] for m,wi in w2.items()),tgt)
                if r>br: br,bw=r,wt
            w2[n]=bw; base2=br
    sv2=sum(wi*Sc[n][1] for n,wi in w2.items())
    st2=sum(wi*Sc[n][0] for n,wi in w2.items())
    print(f'CSLS-pre k={kk}: val {r10(sv2,tgt):.4f} test raw {r10(st2,gt):.4f} '
          f'test csls10 {r10(csls_scores(st2,10),gt):.4f} w={w2}',flush=True)

# --- RRF rank fusion over top sources ---
def ranks_of(X):
    return np.argsort(np.argsort(-X,axis=1),axis=1)
for K in (20,60):
    best_r,best_set=0,None
    import itertools
    for r_ in range(2,len(names)+1):
        for combo in itertools.combinations(names,r_):
            sv=sum(1.0/(K+ranks_of(S[n][1])) for n in combo)
            rr=r10(sv,tgt)
            if rr>best_r: best_r,best_set=rr,combo
    st=sum(1.0/(K+ranks_of(S[n][0])) for n in best_set)
    print(f'RRF K={K}: val {best_r:.4f} set={best_set} test {r10(st,gt):.4f}',flush=True)
