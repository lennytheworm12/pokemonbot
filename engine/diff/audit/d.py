import json,sys,re,difflib
exec(open('/tmp/audit/compare.py').read().split("diff=[];same=0")[0])
def toks(s): return re.findall(r"[A-Za-z_$][\w$]*|\d+|'[^']*'|\S",s)
L=[l.split() for l in open('/tmp/audit/todo9.txt').read().split('\n') if l]
a,b=int(sys.argv[1]),int(sys.argv[2])
for r,k in L[a:b]:
    js=JS[k]; name=k.split('/')[-1]
    ma=re.match(r'^\s*\(([^)]*)\)\s*=>\s*(?!\{)(.*)$',js,re.S)
    if ma: js='%s(%s) { return %s }'%(name,ma.group(1),ma.group(2))
    A=toks(norm(js)); B=toks(norm(R[k]))
    sm=difflib.SequenceMatcher(None,B,A)
    out=[]
    for op,i1,i2,j1,j2 in sm.get_opcodes():
        if op!='equal': out.append('[%s: RS«%s» JS«%s»]'%(op,''.join(B[i1:i2])[:150],''.join(A[j1:j2])[:150]))
    print('%s %s :: %s'%(r,k,' '.join(out)[:600]))
