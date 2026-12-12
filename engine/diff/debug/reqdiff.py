import json,sys,subprocess,os
src=sys.argv[1]
f='/tmp/c_%s.jsonl'%src
subprocess.run(['./target/release/examples/replay_corpus',f],env=dict(os.environ,DUMP='/tmp/d_%s.jsonl'%src),stdout=subprocess.DEVNULL)
J={r['id']:r for r in map(json.loads,open(f))}
def walk(a,b,path,out):
    if type(a)!=type(b): out.append((path,a,b)); return
    if isinstance(a,dict):
        if list(a.keys())!=list(b.keys()): out.append((path+'.keys',list(a.keys()),list(b.keys())))
        for k in a:
            if k in b: walk(a[k],b[k],path+'.'+k,out)
    elif isinstance(a,list):
        if len(a)!=len(b): out.append((path+'.len',len(a),len(b)))
        for i,(x,y) in enumerate(zip(a,b)): walk(x,y,path+'[%d]'%i,out)
    elif a!=b: out.append((path,a,b))
for l in open('/tmp/d_%s.jsonl'%src):
    r=json.loads(l); j=J[r['id']]
    jr=[tuple(x) for x in j['requests']]; rr=[tuple(x) for x in r['reqs']]
    if jr==rr: continue
    i=next((i for i in range(max(len(jr),len(rr))) if i>=len(jr) or i>=len(rr) or jr[i]!=rr[i]))
    if i>=len(jr) or i>=len(rr): print(r['id'],'len',len(jr),len(rr)); continue
    out=[]
    try: walk(json.loads(jr[i][1]),json.loads(rr[i][1]),'',out)
    except Exception as e: out=[('raw',jr[i][1][:200],rr[i][1][:200])]
    print(r['id'],'req',i,jr[i][0],out[:4])
