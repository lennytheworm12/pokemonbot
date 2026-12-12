#!/bin/bash
# prngdiff.sh src id -> first PRNG call mismatch
cd /home/claude/pokemonbot/engine
node /tmp/jsprng.mjs ${F:-/tmp/c_$1.jsonl} $2 2>/tmp/pj.txt >/dev/null
ONLY=$2 PRNGTRACE=1 ./target/release/examples/replay_corpus ${F:-/tmp/c_$1.jsonl} 2>/tmp/pr.txt >/dev/null
python3 - <<'PY'
J=[l.rstrip('\n') for l in open('/tmp/pj.txt') if l.startswith('R ')]
R=[l.rstrip('\n') for l in open('/tmp/pr.txt') if l.startswith('R ')]
for i,(a,b) in enumerate(zip(J,R)):
    if a.split('  #')[0]!=b:
        print('mismatch at call',i); print(' js',J[max(0,i-2):i+2]); print(' rs',R[max(0,i-2):i+2]); break
else: print('no mismatch in',min(len(J),len(R)),'calls; lens',len(J),len(R))
PY
