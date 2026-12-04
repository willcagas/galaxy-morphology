"""Paired class-stratified uncertainty for the frozen development comparisons."""
import json, math, random
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
STATE=ROOT/"training/state"
def read(path):return json.loads(path.read_text())
def paired(a,b,letters,seed=45820):
    ids=sorted(a)
    if set(ids)!=set(b) or set(ids)!=set(letters):raise ValueError("Paired cases incomplete")
    grouped={c:[i for i in ids if letters[i]==c] for c in 'ABCDEFGH'}
    if len(set(map(len,grouped.values())))!=1 or not all(grouped.values()):raise ValueError("Expected equal support by class")
    gains=sum(a[i]>b[i] for i in ids);losses=sum(b[i]>a[i] for i in ids)
    d=gains+losses
    p=min(1.,2*sum(math.comb(d,k) for k in range(min(gains,losses)+1))/2**d)
    vals=[a[i]-b[i] for i in ids];rng=random.Random(seed)
    differences=[[a[k]-b[k] for k in arr] for arr in grouped.values()]
    reps=sorted(sum(sum(rng.choices(g,k=len(g))) for g in differences)/len(ids) for _ in range(10000))
    return dict(n=len(ids),correct_A=sum(a.values()),correct_B=sum(b.values()),difference=sum(vals)/len(ids),resampled_95=[reps[249],reps[9749]],A_only=gains,B_only=losses,mcnemar_exact_two_sided=p)

def brier_difference(after,base,ids,labels,seed=4217):
    """Negative differences mean the trained probabilities improved."""
    by_class=[[after[i]['brier']-base[i]['brier'] for i in sorted(ids) if labels[i]==letter] for letter in 'ABCDEFGH']
    rng=random.Random(seed)
    estimates=sorted(sum(sum(rng.choices(group,k=len(group))) for group in by_class)/len(ids) for _ in range(12000))
    return dict(trained_minus_base=sum(map(sum,by_class))/len(ids),resampled_95=[estimates[299],estimates[11699]],draws=len(estimates))

def main(tag="after"):
    base={r['id']:r for r in read(STATE/'base-results.json')};after={r['id']:r for r in read(STATE/(tag+'-results.json'))}
    assert base.keys()==after.keys()
    out={}
    monitored={k for k,v in read(STATE/'learn/prepare.json')['groups'].items() if v=='validation'}
    split_groups = {g:[k for k,v in base.items() if v['group']==g] for g in ('screen','validation')}
    split_groups['validation_unmonitored_half']=[k for k in split_groups['validation'] if k not in monitored]
    for group,ids in split_groups.items():
        labels={k:base[k]['letter'] for k in ids}
        assert all(after[k]['group']==base[k]['group'] and after[k]['letter']==labels[k] and after[k]['image_sha256']==base[k]['image_sha256'] for k in ids)
        acc={k:int(after[k]['prediction']==labels[k]) for k in ids}
        ref={k:int(base[k]['prediction']==labels[k]) for k in ids}
        subgroup={'paired_vs_base':paired(acc,ref,labels),
           'paired_brier_change':brier_difference(after,base,ids,labels),
           'base_brier':sum(base[k]['brier'] for k in ids)/len(ids),
           'trained_brier':sum(after[k]['brier'] for k in ids)/len(ids),
           'trained_correct_by_class':{c:sum(acc[k] for k in ids if labels[k]==c) for c in 'ABCDEFGH'},
           'trained_class_replies':dict(Counter(after[k]['prediction'] for k in ids))}
        if group=='screen':
            for model in ['astra','opus']:
                frontier={}
                for stage in ['probe','expand','confirm']:
                    for r in read(ROOT/'runner/state'/stage/model/'results.json'):
                        assert base[r['id']]['image_sha256']==r['image_sha256']
                        frontier[r['id']]=int(r['valid'] and r['prediction']==r['label'])
                subgroup['paired_vs_'+model]=paired(acc,frontier,labels)
        out[group]=subgroup
    (STATE/('paired-comparisons.json' if tag=='after' else tag+'-paired-comparisons.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--tag',choices=['after','chosen'],default='after');main(p.parse_args().tag)
