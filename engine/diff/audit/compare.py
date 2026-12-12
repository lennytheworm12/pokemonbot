import json,re,os,sys,difflib
JS=json.load(open('/tmp/audit/js.json'))
ROOT='/home/claude/pokemonbot/engine/src/data/'
kinds={'move_callbacks':'move','ability_callbacks':'ability','item_callbacks':'item','condition_callbacks':'condition'}
def norm(s):
    s=re.sub(r'//[^\n]*','',s)
    s=re.sub(r'/\*.*?\*/','',s,flags=re.S)
    s=s.replace('(0, dex_1.toID)','toID').replace('(0,dex_1.toID)','toID')
    s=re.sub(r'\(0, (\w+)_1\.(\w+)\)',r'\2',s)
    s=re.sub(r'\b\w+_1\.','',s)
    s=re.sub(r'\s+as\s+(const|any|unknown|[A-Z][\w.]*(<[^>]*>)?(\[\])?(\s*\|\s*[A-Z][\w.]*(\[\])?)*)','',s)
    s=re.sub(r'(?<=[\w\)\]])!(?=[.\),;\]\[ ])','',s)
    s=re.sub(r'\(\s*(\w+)\s*:\s*[A-Z][\w<>\[\]| ]*\)',r'(\1)',s)
    s=re.sub(r'(\w+)\s*:\s*(Pokemon|Side|Field|Battle|ActiveMove|Move|Effect|Condition|Item|Ability|Species|string|number|boolean|any|ID|SparseBoostsTable|BoostsTable|PokemonSlot)(\[\])?(?=[,)=])',r'\1',s)
    s=re.sub(r'\s+','',s)
    s=re.sub(r'\(\(this\.effect\)\.(\w+)as\(\w*\)=>void\)',r'this.effect.\1',s)
    s=re.sub(r':(BoostID|SparseBoostsTable|StatIDExceptHP|ID|string|number)(\[\])?(?=[=)\]])',r'',s)
    s=re.sub(r'(\w+(?:\.\w+)*)&&\1\.',r'\1?.',s)
    s=re.sub(r'\((\w+)\)=>',r'\1=>',s)
    s=s.replace(';','').replace(',}','}').replace(',)',')').replace(',]',']')
    s=s.replace('"',"'")
    return s
R={}
for d,kind in kinds.items():
    for fn in sorted(os.listdir(ROOT+d)):
        if not fn.endswith('.rs') or fn=='mod.rs': continue
        eid=fn[:-3].replace('r#','')
        lines=open(ROOT+d+'/'+fn).read().split('\n')
        ctx=''; i=0
        while i<len(lines):
            l=lines[i]
            m=re.match(r'\s*pub mod (condition|self_callbacks|secondary)\b',l)
            if m: ctx={'condition':'condition','self_callbacks':'self','secondary':'secondary'}[m.group(1)]
            m=re.match(r'^(\s*)///\s?(\s*)(\w+)\((.*)\)\s*\{\s*$',l)
            if m and m.group(3).startswith('on') or (m and m.group(3) in ('durationCallback','basePowerCallback','damageCallback','beforeMoveCallback','beforeTurnCallback','priorityChargeCallback')):
                ind=len(m.group(2)); body=[l.split('///',1)[1][1:] if '/// ' in l else l.split('///',1)[1]]
                j=i+1
                if l.rstrip().endswith('{}'): j=len(lines)+1
                while j<len(lines) and lines[j].strip().startswith('///'):
                    t=lines[j].split('///',1)[1]; t=t[1:] if t.startswith(' ') else t
                    body.append(t)
                    if re.match(r'^\s{%d}\}\s*,?\s*$'%ind,t): break
                    j+=1
                key='%s/%s/%s/%s'%(kind,eid,ctx,m.group(3))
                R.setdefault(key,'\n'.join(body))
                i=j
            i+=1
diff=[];same=0;missing=[]
for k,js in JS.items():
    if k not in R: missing.append(k); continue
    name=k.split('/')[-1]
    ma=re.match(r'^\s*\(([^)]*)\)\s*=>\s*(?!\{)(.*)$',js,re.S)
    if ma: js='%s(%s) { return %s }'%(name,ma.group(1),ma.group(2))
    ma=re.match(r'^\s*\(([^)]*)\)\s*=>\s*\{(.*)\}\s*$',js,re.S)
    if ma: js='%s(%s) {%s}'%(name,ma.group(1),ma.group(2))
    a,b=norm(js),norm(R[k])
    if a==b: same+=1
    else:
        r=difflib.SequenceMatcher(None,a,b).ratio()
        diff.append((r,k))
print('same',same,'diff',len(diff),'no-rust-doc',len(missing))
json.dump({'diff':sorted(diff),'missing':missing},open('/tmp/audit/result.json','w'))
for r,k in sorted(diff)[:int(sys.argv[1]) if len(sys.argv)>1 else 40]: print('%.3f %s'%(r,k))
