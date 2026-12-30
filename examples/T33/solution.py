"""Deterministic layout and visibility probes. Standard library only."""



def build(mode,a=4,b=9):
    if mode not in ("patch","pool","external") or min(a,b)<1:
        raise ValueError("invalid layout")
    lengths={"patch":(a,b),"pool":(2,2),"external":(1,1)}[mode]
    i,j = lengths
    return ["ask"]+["A"]*i+["read","then"]+["B"]*j+["turn"]


def read(index,a,b,leak=False):
    """All visible scores equal. Read the most recent preceding image."""
    if not 0 <= index < 6 or not a or not b:
        raise ValueError("invalid query")
    if index < 1:
        return 0.
    memory = a+b if leak else a if index < 4 else b
    return sum(memory)/len(memory)

def allocate(priority, count):
    if not 0 <= count <= len(priority) or sorted(priority)!=list(range(len(priority))):
        raise ValueError("expected a complete ranking and a feasible budget")
    return sorted(priority[:count])


def budget(n):
    # Three synthetic pairs. Values are the minimum priority ranks needed.
    cases=[(30,25),(40,12),(37,22)]
    order=list(range(47,-1,-1))
    a,b=allocate(order,n),allocate(order,64-n)
    ok=[(48-i in a,48-j in b) for i,j in cases]
    return sum(x for x,_ in ok),sum(y for _,y in ok),sum(x and y for x,y in ok)


if __name__=="__main__":
    for mode in ("patch","pool","external"):
        print(mode,len(build(mode)),build(mode))
    for leak in [False,True]:
        print("leak",leak, [read(2,[1]*4,[x]*9,leak) for x in (2,5)])
    print("correct out of three",budget(32),budget(48))
