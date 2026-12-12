import json,sys
# usage: show.py corpus id start end
f,i,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
for l in open(f):
    r=json.loads(l)
    if r['id']==i:
        lg=[x for x in r['log'] if not x.startswith('|t:|')]
        for k in range(a,min(b,len(lg))): print(k,lg[k])
        break
