from pathlib import Path as _Path

_source = _Path(__file__).with_name("solution.py")
exec(compile(_source.read_bytes(), str(_source), "exec"))

held = activations("debt gain rain day")
a = calibrate("sun rain day rain")
b = calibrate("gain loss debt gain")
weather, finance = evaluate(held, a), evaluate(held, b)
assert weather[1] == 1 and finance[1] == 0
assert weather[0][0] == -1 and abs(finance[0][0] + 4) <= b / 2
assert weather[2] > finance[2]
assert evaluate(torch.tensor([0.4]), 1.0)[0].item() == 0.0
print("step / reconstruction / clipped / MSE", a, weather, b, finance)
