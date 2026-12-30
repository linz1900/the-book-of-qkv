a,b = 'abcabcab','abcabcac'
grams=lambda s:{s[i:i+3] for i in range(len(s)-2)}
x,y=grams(a),grams(b)
print(sorted(x),sorted(y),len(x&y)/len(x|y))
assert a!=b and len(x&y)/len(x|y)==.75
