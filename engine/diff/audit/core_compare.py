import json,re,os,difflib,sys
exec(open('/tmp/audit/compare.py').read().split("R={}")[0])  # gets norm
C=json.load(open('/tmp/audit/core.json'))
ROOT='/home/claude/pokemonbot/engine/src/'
dirs={'Battle':'battle','BattleActions':'battle_actions','Pokemon':'pokemon','Side':'side','Field':'field','BattleQueue':'battle_queue'}
def snake(n): return re.sub(r'(?<!^)(?=[A-Z])','_',n).lower()
res=[];missing=[]
for k,js in C.items():
    cls,meth=k.split('.')
    d=ROOT+dirs[cls]+'/'
    cand=[d+snake(meth)+'.rs']
    txt=None
    for f in cand:
        if os.path.exists(f): txt=open(f).read()
    if txt is None: missing.append(k); continue
    # find comment block starting with '//\s*\tmeth(' 
    lines=txt.split('\n'); blk=None
    for i,l in enumerate(lines):
        m=re.match(r'^\s*//\s?(\t*|\s*)(?:async\s+)?\*?%s\s*\(.*\{\s*$'%re.escape(meth),l)
        if m:
            ind=m.group(1); body=[]
            for l2 in lines[i:]:
                if not re.match(r'^\s*//',l2): break
                t=re.sub(r'^\s*//\s?','',l2); body.append(t)
                if re.match(r'^%s\}\s*$'%re.escape(ind),t) and len(body)>1: break
            blk='\n'.join(body); break
    if blk is None: missing.append(k+' (no comment)'); continue
    a,b=norm(js),norm(blk)
    if a!=b: res.append((difflib.SequenceMatcher(None,a,b).ratio(),k))
print('diff',len(res),'missing',len(missing))
json.dump({'diff':sorted(res),'missing':missing},open('/tmp/audit/core_result.json','w'))
for r,k in sorted(res): print('%.3f %s'%(r,k))
