# setdoc.py key... -> replace the Rust /// JS doc block of each handler with the current @pkmn/sim source
# (after the Rust body has been ported), so compare.py stops listing it.
import json,re,os,sys
JS=json.load(open('/tmp/audit/js.json'))
ROOT='/home/claude/pokemonbot/engine/src/data/'
kinds={'move':'move_callbacks','ability':'ability_callbacks','item':'item_callbacks','condition':'condition_callbacks'}
for key in sys.argv[1:]:
    kind,eid,ctx,name=key.split('/')
    path=ROOT+kinds[kind]+'/'+eid+'.rs'
    if not os.path.exists(path): path=ROOT+kinds[kind]+'/r#'+eid+'.rs'
    lines=open(path).read().split('\n')
    cur=''; i=0; done=False
    while i<len(lines):
        l=lines[i]
        m=re.match(r'\s*pub mod (condition|self_callbacks|secondary)\b',l)
        if m: cur={'condition':'condition','self_callbacks':'self','secondary':'secondary'}[m.group(1)]
        m=re.match(r'^(\s*)///\s?(\s*)(\w+)\((.*)\)\s*\{\s*$',l)
        if m and m.group(3)==name and cur==ctx:
            ind=len(m.group(2)); j=i
            if not l.rstrip().endswith('{}'):
                j=i+1
                while j<len(lines) and lines[j].strip().startswith('///'):
                    t=lines[j].split('///',1)[1]; t=t[1:] if t.startswith(' ') else t
                    if re.match(r'^\s{%d}\}\s*,?\s*$'%ind,t): break
                    j+=1
            js=JS[key].split('\n')
            last=js[-1]; strip=len(last)-len(last.lstrip())
            body=[js[0]]+[x[strip:] if x[:strip].strip()=='' else x.lstrip() for x in js[1:]]
            pre=m.group(1)
            lines[i:j+1]=[(pre+'/// '+x).rstrip() for x in body]
            done=True; break
        i+=1
    if done: open(path,'w').write('\n'.join(lines)); print('ok',key)
    else: print('NOT FOUND',key)
