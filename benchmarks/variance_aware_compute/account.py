"""Population-moment compute accounting for per-example recursion traces.

Rows are samples, columns are recursion calls. Stopped samples stay in the
denominator with zero queries/keys. FLOP convention: one multiply-add = 2 FLOPs.
"""
from statistics import mean
from typing import Sequence
import json
import argparse

def summarize(q: Sequence[Sequence[int]], k: Sequence[Sequence[int]] | None = None, *, width=128, ff=512):
    """Full MHA/2-linear FFN reference and pair counts (not a hardware estimator)."""
    k = q if k is None else k
    if not q or not q[0] or len(q)!=len(k):
        raise ValueError("Need nonempty matched sample-by-step matrices")
    if any(len(row)!=len(q[0]) for row in [*q,*k]):
        raise ValueError("Ragged trace: represent exited rows with zero")
    if any(type(x) is not int or x<0 for row in [*q,*k] for x in row):
        raise ValueError("Counts must be nonnegative integers")
    if type(width) is not int or type(ff) is not int or min(width,ff)<=0:
        raise ValueError("Positive integer model dimensions required")
    B=len(q); steps=[]
    for a,b in zip(zip(*q),zip(*k)):
        ma,mb=mean(a),mean(b)
        pairs=sum(x*y for x,y in zip(a,b))
        cov=pairs/B-ma*mb
        # For full MHA Q/O project active Q and K/V project active K.
        linear=4*width**2*sum(a)+4*width**2*sum(b)+4*width*ff*sum(a)
        exact=4*width*pairs+linear
        naive=4*width*B*ma*mb+linear
        steps.append(dict(mean_q=ma,mean_k=mb,population_covariance=cov,
                          exact_pairs=pairs,mean_product_pairs=B*ma*mb,
                          padded_pair_slots=B*max(a)*max(b),active_query_tokens=sum(a),
                          active_key_tokens=sum(b),exact_flops=exact,mean_product_flops=naive,
                          biomor_eq10_exact=4*width*pairs+4*width*ff*sum(a) if a==b else None))
    return dict(samples=B,steps=steps,exact_pairs=sum(x['exact_pairs'] for x in steps),
                mean_product_pairs=sum(x['mean_product_pairs'] for x in steps),
                padded_pair_slots=sum(x['padded_pair_slots'] for x in steps),
                exact_flops=sum(x['exact_flops'] for x in steps),
                mean_product_flops=sum(x['mean_product_flops'] for x in steps))

def fixtures():
    return {
      "uniform": [[128,64,32,16] for _ in range(4)],
      "heterogeneous": [[128,128,64,32],[128,96,48,24],[128,32,16,8],[128,0,0,0]],
    }

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',help='JSON object with queries and optional keys, both sample by step')
    parser.add_argument('--width',type=int,default=128);parser.add_argument('--ff',type=int,default=512)
    args=parser.parse_args()
    if args.trace:
        with open(args.trace) as f:t=json.load(f)
        out=summarize(t['queries'],t.get('keys'),width=args.width,ff=args.ff)
    else:out={n:summarize(v,width=args.width,ff=args.ff) for n,v in fixtures().items()}
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
