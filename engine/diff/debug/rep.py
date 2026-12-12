# rep.py: safe replace helper. usage in python: from rep import rep; rep(path, old, new, count=1)
def rep(p, old, new, count=1):
    s = open(p).read()
    n = s.count(old)
    if n == 0:
        raise SystemExit('NOT FOUND in %s: %r' % (p, old[:80]))
    s = s.replace(old, new) if count == 0 else s.replace(old, new, count)
    open(p, 'w').write(s)
    print('ok', p, n)
