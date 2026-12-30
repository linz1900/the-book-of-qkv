import json
from solution import fixture,recover

def test_generation_one(tmp_path):
    d=fixture(tmp_path,1,b'{"step":true,"weights":[1]}')
    assert recover(tmp_path,1)[0] is None
    older=fixture(tmp_path,0,b'{"step":0,"weights":[2]}')
    assert recover(tmp_path,1)[0][0]['weights']==[2]
    meta=older/'manifest.json'
    meta.write_text(json.dumps(dict(json.loads(meta.read_bytes()),version=True)))
    assert recover(tmp_path,1)[0] is None
