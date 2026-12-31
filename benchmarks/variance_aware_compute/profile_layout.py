"""Controlled CPU/GPU SDPA layout microbenchmark, not trained-model accuracy."""
import argparse, json, time, statistics, platform
import torch
from torch import nn
from torch.nn import functional as F
from account import fixtures, summarize

class Block(nn.Module):
    def __init__(self,d,ff,heads):
        super().__init__();self.heads=heads
        self.qkv=nn.Linear(d,3*d,bias=False);self.o=nn.Linear(d,d,bias=False)
        self.ff=nn.Sequential(nn.Linear(d,ff,bias=False),nn.GELU(),nn.Linear(ff,d,bias=False))
    def forward(self,x,valid=None):
        b,n,d=x.shape
        q,k,v=self.qkv(x).reshape(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        mask=valid[:,None,None,:] if valid is not None else None
        h=x+self.o(F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(1,2).reshape(b,n,d))
        return h+self.ff(h)

def run(block,states,trace,padded):
    states=[v.clone() for v in states]
    for counts in zip(*trace):
        if padded:
            ids=[i for i,n in enumerate(counts) if n]
            if not ids:continue
            maxn=max(counts);x=states[0].new_zeros((len(ids),maxn,states[0].shape[-1]))
            mask=torch.arange(maxn,device=x.device)[None,:]<torch.tensor([counts[i] for i in ids],device=x.device)[:,None]
            for j,i in enumerate(ids):x[j,:counts[i]]=states[i][:counts[i]]
            y=block(x,mask)
            for j,i in enumerate(ids):states[i][:counts[i]]=y[j,:counts[i]]
        else:
            for i,n in enumerate(counts):
                if n:states[i][:n]=block(states[i][:n].unsqueeze(0))[0]
    return states

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--repeats',type=int,default=12);p.add_argument('--threads',type=int,default=2);p.add_argument('--output');a=p.parse_args()
    if a.repeats<3:raise ValueError("At least three repetitions")
    torch.set_num_threads(a.threads);torch.manual_seed(19)
    d,ff=128,512;block=Block(d,ff,4).to(a.device).eval()
    states=[torch.randn(128,d,device=a.device) for _ in range(4)]
    sync=lambda:torch.cuda.synchronize() if a.device.startswith('cuda') else None
    out={'provenance':{'torch':torch.__version__,'device':a.device,'threads':a.threads,'platform':platform.platform(),'repeats':a.repeats,'seed':19},'fixtures':{}}
    with torch.inference_mode():
        for name,trace in fixtures().items():
            row=summarize(trace,width=d,ff=ff)
            # This padded implementation drops fully exited rows; accounting above assumes all B rows.
            row['executed_padded_pair_slots']=sum(sum(n>0 for n in c)*max(c)**2 for c in zip(*trace))
            row['params']=sum(v.numel() for v in block.parameters())
            for _ in range(3):u=run(block,states,trace,False);v=run(block,states,trace,True)
            row['max_abs_output_difference']=max((x-y).abs().max().item() for x,y in zip(u,v));assert row['max_abs_output_difference']<1e-4
            results={False:[],True:[]}
            for rep in range(a.repeats):
                for layout in ([False,True] if rep%2==0 else [True,False]):
                    sync();t=time.perf_counter();run(block,states,trace,layout);sync();results[layout].append((time.perf_counter()-t)*1000)
            for mode,label in [(False,'compact'),(True,'padded')]:
                vals=results[mode];row[label+'_ms']=vals;row[label+'_median_ms']=statistics.median(vals)
            out['fixtures'][name]=row
    s=json.dumps(out,indent=2);print(s)
    if a.output:open(a.output,'w').write(s+'\n')
if __name__=='__main__':main()
