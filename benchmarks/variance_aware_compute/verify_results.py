"""Independent arithmetic audit of committed results (stdlib only)."""
import json,math,statistics
from pathlib import Path
from fractions import Fraction
root=Path(__file__).parent
def load(n):return json.loads((root/'results'/n).read_text())
a=load('layout_cpu.json')
uniform=[[128,64,32,16]]*4
hetero=[[128,128,64,32],[128,96,48,24],[128,32,16,8],[128,0,0,0]]
for name,t in [('uniform',uniform),('heterogeneous',hetero)]:
    r=a['fixtures'][name]
    # Independent expansion, not account.summarize.
    exact=sum(v*v for row in t for v in row)
    mean=sum(Fraction(sum(c)**2,len(c)) for c in zip(*t))
    assert exact==r['exact_pairs'] and mean==r['mean_product_pairs']
    assert sum(sum(n>0 for n in c)*max(c)**2 for c in zip(*t))==r['executed_padded_pair_slots']
    assert r['max_abs_output_difference']<1e-4
    for label in ['compact','padded']:
        assert statistics.median(r[label+'_ms'])==r[label+'_median_ms']
    print(name,'arithmetic and timings PASS')
for name in ('recamplify_cpu.json','gmr_cpu.json'):
    j=load(name);d=j['width'];ff=j['ff'];r=j['unique_repeated_layers']
    assert len(j['rows'])==6
    for z in j['rows']:
        B,S=z['batch_shape'];L=z['physical_layer_calls']
        assert L==j['unique_stem_layers']+j['unique_exit_layers']+r*(z['executed_recursion_cycles_excluding_readout']+1)
        assert z['valid_token_layer_slots']==L*sum(z['token_lengths'])
        assert z['padded_token_layer_slots']==L*B*S
        assert z['valid_attention_pair_slots']==L*sum(x*x for x in z['token_lengths'])
        assert z['padded_attention_pair_slots']==L*B*S*S
        assert z['dense_gemm_flop_proxy']==L*(8*B*S*d*d+6*B*S*d*ff+4*B*S*S*d)
        assert z['median_ms']==statistics.median(z['ms'])
        assert all(math.isfinite(v) and v>0 for v in z['ms'])
        if z['reported_expected_cycles'] is not None:
            assert 1<=z['reported_expected_cycles']<=z['executed_recursion_cycles_excluding_readout']+1e-5
    print(name,'six measured conditions PASS')
