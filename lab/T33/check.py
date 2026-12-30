"""Read by equal scores. Ranks start at one, text offsets start at zero."""
def route(text, spans, counts):
    if len(spans)!=len(counts) or min(counts)<1 or sorted(set(spans))!=spans:
        raise ValueError("invalid visual spans")
    if any(i not in range(len(text)) for i in spans):
        raise IndexError("outside prompt")
    sizes=dict(zip(spans, counts))
    return [(i,j) for i in range(len(text)) for j in range(sizes.get(i,1))]

def select(order, n):
    if not 0<=n<=len(order) or sorted(order)!=list(range(len(order))):
        raise ValueError("unavailable or repeated patch")
    return sorted(order[:n])

def score(q):
    order=list(range(47,-1,-1))
    a,b=select(order,q),select(order,64-q)
    rows=[(48-i in a,48-j in b) for i,j in [(30,25),(40,12),(37,22)]]
    return [sum(v) for v in zip(*rows)]+[sum(map(all,rows))]

def average(i,b,leak=False):
    prior = [1]*4 if i>=1 else []
    vals = prior + [b]*9 if leak else [b]*9 if i>=4 else prior
    return sum(vals)/len(vals) if vals else 0

s="ask A read then B turn".split()
for n,target in zip([[4,9],[2,2],[1,1]], [17,8,6]):
    out=route(s,[1,4],n)
    print(n,len(out),out.index((2,0)))
    assert len(out)==target
assert average(0,2)==0 and average(5,2)==2
for leak in [False,True]:
    pair=[average(2,b,leak) for b in [2,5]]
    print(leak,pair)
    assert (pair[0]!=pair[1])==leak
print(score(32),score(48))
assert score(32)==[1,3,1] and score(48)==[3,1,1]
for order,n in [([0,0],1),([1,0],3)]:
    try: select(order,n)
    except ValueError: pass
    else: raise AssertionError
