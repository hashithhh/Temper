import gzip,json,re
from collections import Counter
from prepare import D,tasks,norm,gram,pq,Path
def audit():
 ev=[]
 for f in ['h','m']:
  for r in map(json.loads,gzip.open(D/(f+'.gz'))):
   p=r['prompt']
   ev.append((r['task_id'],p.split('"""')[1] if '"""' in p else p,r['entry_point']))
 ev.extend((k,q,'') for k,q,r in tasks() if k.startswith('abc'))
 index=[(k,t,n,norm(t),gram(t)) for k,t,n in ev]
 dropped=[];seen=set();kept=[]
 for r in pq.read_table(D/'train.parquet').to_pylist():
  i=r['task_id'];t=r['text'];g=gram(t);w=norm(t);fn=set(re.findall(r'def\s+(\w+)',r['code']))
  best=max((len(g&s)/max(1,len(g|s)),k,p) for k,p,_,_,s in index)
  hits=dict(id=[k for k,*_ in index if k=='Mbpp/'+str(i)],exact=[k for k,_,_,v,_ in index if v==w],function=[k for k,_,n,_,_ in index if n in fn],similarity=[k for k,_,_,_,s in index if len(g&s)/max(1,len(g|s))>=.5])
  reason=next((k for k,v in hits.items() if v),None)
  if not reason:reason='repeat' if tuple(w) in seen else 'test_count' if len(r['test_list'])<3 else 'interface' if len(fn)!=1 else None
  if reason:dropped.append(dict(train=i,reason=reason,hits=hits,jaccard=best[0],nearest=best[1],train_text=t,eval_text=best[2]))
  else:kept.append(i);seen.add(tuple(w))
 old=json.load(open('logs/split.json'))
 assert kept==old['ids'] and set(str(x['train']) for x in dropped)==set(old['removed'])
 border=sorted([x for x in dropped if x['reason']=='similarity'],key=lambda x:(x['jaccard'],x['train']))[:5]
 out=dict(threshold=.5,priority_counts=Counter(x['reason'] for x in dropped),all_hits=Counter(k for x in dropped for k,v in x['hits'].items() if v),borderline=border,dropped=dropped)
 return out
if __name__=='__main__':
 d=audit();Path('logs/dedup.json').write_text(json.dumps(d,indent=2));print(d['priority_counts'],d['all_hits'])
 for x in d['borderline']:print(x['train'],x['nearest'],x['jaccard'],x['train_text'][:90])
