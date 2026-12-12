#!/bin/bash
# run.sh -> runs replay on the three small corpora, prints summary + first-diff categories
cd /home/claude/pokemonbot/engine
cargo build --release --example replay_corpus 2>&1 | grep -E "^error" -A7 | head -30
for s in ${@:-ou rand chaos}; do
  f=/tmp/c_$s.jsonl; [ -f /home/claude/corpus/$s.jsonl ] && [ -n "$BIG" ] && f=/home/claude/corpus/$s.jsonl
  timeout 600 ./target/release/examples/replay_corpus $f v > /tmp/rp_$s.txt 2>/tmp/rp_$s.err
  echo "== $s: $(tail -1 /tmp/rp_$s.txt)"
  python3 - $s <<'PY'
import sys,re,collections
s=sys.argv[1]; L=open('/tmp/rp_%s.txt'%s).read().split('\n')
c=collections.Counter(); ex={}
for i,l in enumerate(L):
    if 'LOGDIFF' in l or 'REQDIFF' in l or 'PANIC' in l:
        if 'PANIC' in l: k='PANIC'
        else:
            js=L[i+2] if 'LOGDIFF' in l else L[i+1]
            m=re.search(r'"\|([^|"]*)',js); k=('REQ ' if 'REQ' in l else '')+(m.group(1) if m else js[:30])
        c[k]+=1; ex.setdefault(k,l.split()[0])
for k,v in c.most_common(12): print('  %3d %-20s e.g. battle %s'%(v,k,ex[k]))
PY
done
