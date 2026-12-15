"""Score an intentional CPU sampler change using the unmodified production PFMs.
Run beside regress.py and manifest.json. Accepts explicit paired CPU PFMs at 128 spp d4.
The lower noise bound in regress.py applies to unchanged samplers only.
"""
from pathlib import Path
import argparse, json, sys
import numpy as np
import regress as r

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--frames',type=Path,required=True,help='cpu_{room,offset}_640x480_d4_spp128_s{37,101}.pfm and matching pair.py JSON records')
    p.add_argument('--json',type=Path)
    a=p.parse_args()
    manifest=r.load_manifest(a.bundle)
    refs=r.load_refs(a.bundle,manifest)
    rows=[]
    bins=set()
    for scene in ('room','offset'):
        ab=refs[scene]
        truth=(ab['A']+ab['B'])/2
        for seed in (37,101):
            name=f'cpu_{scene}_640x480_d4_spp128_s{seed}.pfm'
            rel='frames/cpu/'+name
            base,bh=r.read_pfm(a.bundle/rel)
            frame=a.frames/name
            test,th=r.read_pfm(frame)
            rec=json.loads(frame.with_suffix('.json').read_text())
            if (rec['output']!=th or rec['baseline']!=bh or bh!=next((f['sha256'] for f in manifest['frames'] if f['file']==rel),None)
                or rec['scene']!=manifest['files'][f'build/{scene}.br']['sha256']
                or rec['command'][3:8]!=['640','480','128','4',str(seed)]
                or not r.HEX64.fullmatch(rec['exe']) or any(np.array_equal(test,ref) for ref in (ab['A'],ab['B'],truth))):
                raise ValueError(f'Invalid provenance or reference leakage: {name}')
            bins.add(rec['exe'])
            b,c=r.l2(base,truth),r.l2(test,truth)
            y=r.signed_bias(test,truth)[-1]
            rows.append(dict(frame=name,production_l2=b,candidate_l2=c,ratio=c/b,signed_y=y,passed=c<=b*1.03 and abs(y)<=.002))
    if len(bins)!=1: raise ValueError('mixed binaries')
    result=dict(exe=bins.pop(),rows=rows,passed=all(row['passed'] for row in rows))
    output=json.dumps(result,indent=2)
    if a.json:a.json.write_text(output+'\n')
    print(output)
    return 0 if result['passed'] else 1
if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,KeyError,ValueError,r.Invalid) as e:
        print(e,file=sys.stderr)
        sys.exit(3)
