import pytest,json,random,hashlib
from solution import save,read

def test_generation_one(tmp_path):
    rng=random.Random(0)
    with pytest.raises(ValueError):
        save(tmp_path,1,{'step':True},rng,2)
    d=save(tmp_path,1,{'step':1},rng,2)
    meta=d/'manifest.json'
    m=json.loads(meta.read_bytes())
    for k in ('version','cursor','step','size'):
        meta.write_text(json.dumps(dict(m,**{k:True})))
        with pytest.raises(ValueError):read(d)
    bad=b'{"step":true}'
    (d/'state.json').write_bytes(bad)
    meta.write_text(json.dumps(dict(m,size=len(bad),sha256=hashlib.sha256(bad).hexdigest())))
    with pytest.raises(ValueError):read(d)
