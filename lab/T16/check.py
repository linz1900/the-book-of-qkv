def state(piece):
    slots = ['[','0123456789',',','0123456789',']']
    for i,c in enumerate('[1'+piece):
        if i>=len(slots) or c not in slots[i]: return 'invalid'
    return 'complete' if i==4 else 'prefix'
assert .6*.5 < .4*.9
tokens=[',7]0',',7]',',7',']']
print([state(t) for t in tokens])
assert [state(t) for t in tokens]==['invalid','complete','prefix','invalid']
