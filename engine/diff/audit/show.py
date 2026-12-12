import json,sys
sys.argv+=[]
exec(open('/tmp/audit/compare.py').read().split("diff=[];same=0")[0])
for k in sys.argv[1:]:
    print('==',k); print('JS :',norm(JS.get(k,''))[:700]); print('RS :',norm(R.get(k,''))[:700])
