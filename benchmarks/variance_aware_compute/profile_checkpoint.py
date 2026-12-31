"""Profile released recAMPLIFY checkpoint, with real layer counts, not inferred depth.

The pinned HF code is imported explicitly from an inspected local snapshot.
No remote execution, no downloads at runtime. For downloading see README.
"""
import argparse, hashlib, importlib.util, json, platform, resource, statistics, sys, time, types
from pathlib import Path
import torch
import transformers

REVISION='8cd7242bab2476825f52aacf784882139c309468'
MODELS=('recamplify-1m','gmr-halt-only')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def load(root,name):
    # Local package import supports the upstream relative import ".amplify".
    pkg=types.ModuleType('_profile_recamplify');pkg.__path__=[str(root)];sys.modules[pkg.__name__]=pkg
    from _profile_recamplify.recamplify import RecAMPLIFY
    from _profile_recamplify.tokenizer import ProteinTokenizer
    path=root/name
    model,info=RecAMPLIFY.from_pretrained(str(path),local_files_only=True,output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise RuntimeError(f'Checkpoint load mismatch: {info}')
    tok=ProteinTokenizer.from_pretrained(str(path),local_files_only=True)
    return model.eval(),tok

def read_seq(path):
    return ''.join(x.strip() for x in path.read_text().splitlines() if not x.startswith('>'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--repeats',type=int,default=3);p.add_argument('--depths',type=int,nargs='+',default=[1,2,4]);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(a.threads)
    if a.repeats<3 or min(a.depths)<1:raise ValueError("Need >=3 repeats and positive depths")
    model,tok=load(a.snapshot.resolve(),a.model);model=model.to(a.device)
    cfg=model.config;root=Path(__file__).parent
    files=[root/'fixtures/P69905.fasta',root/'fixtures/P68871.fasta']
    seqs=[read_seq(x) for x in files]
    assert min(map(len,seqs))>=96
    out={'model':a.model,'checkpoint_repo':'chandar-lab/recamplify','revision':REVISION,'weight_sha256':sha(a.snapshot/a.model/'model.safetensors'),
         'code_sha256':{f:sha(a.snapshot/f) for f in ('amplify.py','recamplify.py','tokenizer.py')},
         'fixture_sha256':{f.name:sha(f) for f in files},
         'environment':{'torch':torch.__version__,'transformers':transformers.__version__,'python':platform.python_version(),'device':a.device,'threads':a.threads,'platform':platform.platform(),'repeats':a.repeats},
         'unique_parameters':sum(x.numel() for x in model.parameters()),'unique_stem_layers':cfg.no_recur_layers,'unique_exit_layers':cfg.no_exit_layers,'unique_repeated_layers':cfg.num_core_layers-cfg.no_recur_layers-cfg.no_exit_layers,
         'width':cfg.hidden_size,'ff':cfg.intermediate_size,'rows':[]}
    sync=lambda:torch.cuda.synchronize() if a.device.startswith('cuda') else None
    calls=[]
    def hook(i):
        def record(module,args):calls.append((i,list(args[0].shape)))
        return record
    hooks=[v.register_forward_pre_hook(hook(i)) for i,v in enumerate(model.core_layers)]
    with torch.inference_mode():
        for label,lengths in [('uniform',(64,64)),('heterogeneous',(32,96))]:
            encoded=tok([x[:n] for x,n in zip(seqs,lengths)],padding=True,return_tensors='pt')
            encoded={k:v.to(a.device) for k,v in encoded.items() if k in ('input_ids','attention_mask','position_ids')}
            # Replace one genuine residue per sequence with MASK; never claim quality results.
            encoded['input_ids'][:,5]=tok.mask_token_id
            lens=encoded['attention_mask'].sum(1).tolist()
            for depth in a.depths:
                model.set_num_cycles(depth);calls.clear();output=model(**encoded)
                if not torch.isfinite(output.logits).all():raise RuntimeError('Nonfinite output')
                trace=list(calls);expected=None if output.avg_cycles is None else output.avg_cycles.item()
                del output
                stem=cfg.no_recur_layers;ex=cfg.no_exit_layers;r=cfg.num_core_layers-stem-ex
                rec_calls=sum(stem<=i<stem+r for i,_ in trace);assert rec_calls%r==0
                executed_cycles=rec_calls//r-1  # includes the separately executed readout core
                assert all(shape[:2]==list(encoded['input_ids'].shape) for _,shape in trace)
                assert len(trace)==stem+rec_calls+ex
                for h in hooks:h.remove()
                vals=[]
                if a.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
                for _ in range(a.repeats):
                    sync();start=time.perf_counter();o=model(**encoded);sync();vals.append((time.perf_counter()-start)*1000);del o
                hooks=[v.register_forward_pre_hook(hook(i)) for i,v in enumerate(model.core_layers)]
                B,S=encoded['input_ids'].shape;layers=len(trace);d,ff=cfg.hidden_size,cfg.intermediate_size
                # Dense nominal GEMM work for bidirectional MHA and three SwiGLU projections.
                # Not kernel-measured FLOPs; padded SDPA may use backend-specific optimizations.
                gemm=lambda n:8*n*d*d+6*n*d*ff
                out['rows'].append({'layout':label,'residue_lengths':list(lengths),'token_lengths':lens,'batch_shape':[B,S],'limit_cycles':depth,
                    'reported_expected_cycles':expected,'executed_recursion_cycles_excluding_readout':executed_cycles,
                    'executed_unique_core_readout_calls':r,'physical_layer_calls':layers,
                    'valid_token_layer_slots':sum(lens)*layers,'padded_token_layer_slots':B*S*layers,
                    'valid_attention_pair_slots':sum(n*n for n in lens)*layers,'padded_attention_pair_slots':B*S*S*layers,
                    'dense_gemm_flop_proxy':int(layers*(gemm(B*S)+4*B*S*S*d)),
                    'condition_peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,
                    'ms':vals,'median_ms':statistics.median(vals)})
                print(a.model,label,depth,'expected',expected,'executed',executed_cycles,'blocks',layers,'ms',round(statistics.median(vals),2),flush=True)
    for h in hooks:h.remove()
    out['process_peak_rss_kib_linux']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if sys.platform.startswith('linux') else None
    a.output.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
