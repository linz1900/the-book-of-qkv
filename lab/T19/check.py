"""A counterfactual field change. Slots are records, not natural-language tokens."""
from dataclasses import dataclass
@dataclass(frozen=True)
class Row:
    line: int
    station: str
    train: str
    platform: str

q=('Blue','R7')
gold=Row(17,*q,'3')
bad=Row(17,*q,'8')
def retrieve(rows):
    return sorted(rows,key=lambda r:-sum((r.station==q[0],r.train==q[1])))[:5]
def answer(rows,follow=True,demo=''):
    r=next((r for r in rows if (r.station,r.train)==q),None)
    field=r.platform if r and r.platform and follow else '3'
    return ('P-' if demo.startswith('P-') else '')+field,r.line if r else None, bool(r and r.platform==field),field=='3'

corpus=[Row(i,'Blue',f'S{i}','5') for i in range(1,7)]+[gold]
shown=retrieve(corpus)
assert shown[0]==gold
for rows in ([],shown,[gold],[bad],[Row(17,*q,'')]):
    print(answer(rows),answer(rows,False),answer(rows,demo='P-6'))
    assert answer(rows,demo='P-6')[1:]==answer(rows)[1:]
assert answer([bad])==('8',17,True,False)
assert answer([bad],False)==('3',17,False,True)
assert not answer(retrieve(corpus[:-1]))[2]
