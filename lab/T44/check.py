"""Test process-level visibility in an isolated temporary directory. No crash durability claim."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys, subprocess, os, json, copy

def tick(s):
    i=s['cursor']%7+1
    s['seed']=(7*s['seed']+3)%17
    error=s['w']*i - (i+1+s['seed']/17)
    s['g']+=error*i/2
    s['cursor']+=1
    s['micro']+=1
    if s['micro']==2:
        s['m']=0.8*s['m']+s['g']
        s['w']-=0.01*s['m']
        s.update(g=0.,micro=0,step=s['step']+1)
    return (i,error**2/2,s['m'],s['w'])

def write(d,s,flag):
    stage=d/('stage-%03d'%s['step'])
    stage.mkdir()
    for name,keys in (('model',['w','m','g']),('loader',['cursor','seed','micro','step'])):
        (stage/name).write_text(json.dumps({k:s[k] for k in keys}))
    if flag=='before': os._exit(21)
    stage.rename(d/('live-%03d'%s['step']))
    if flag=='after': os._exit(22)

def read(d):
    p=max(d.glob('live-*'))
    return json.loads((p/'model').read_text())|json.loads((p/'loader').read_text())

def fresh():
    return dict(w=0.,m=0.,g=0.,cursor=0,seed=4,micro=0,step=0)

if __name__=='__main__':
    if len(sys.argv)==3:
        d=Path(sys.argv[1])
        s=read(d)
        while s['step']<20: tick(s)
        write(d,s,sys.argv[2])
    s=fresh()
    base=[tick(s) for i in range(42)]
    for flag,expected,code in [('before',10,21),('after',20,22)]:
        with TemporaryDirectory() as path:
            d=Path(path)
            s=fresh()
            for _ in range(20): tick(s)
            write(d,s,'keep')
            child=subprocess.run([sys.executable,__file__,path,flag])
            assert child.returncode==code
            loaded=read(d)
            start=loaded['step']
            assert start==expected
            resumed=[tick(loaded) for _ in range(2*start,42)]
            assert resumed==base[2*start:]
            print(flag,'next update',start+1,'checked microsteps',len(resumed),'last',resumed[-1])
    s=fresh()
    for _ in range(27): tick(s)
    for k in [None,'g','seed','cursor']:
        t=copy.deepcopy(s)
        if k is not None: t[k]=fresh()[k]
        out=tick(t)
        print(k,out)
        assert (out==base[27])==(k is None)
