# T44 • Decoder recovery and rejection test

In a fresh working copy of this directory use Python with CPU PyTorch 2.9.1, without -O. Run, in order,

    python project.py sample
    python project.py sample --verify
    python test_release.py

The first command requires a new sample directory. It trains small local models, writes a test bundle and verifies it. The second verifies existing files only. The third changes disposable copies only. All interface calls are in process. A rejected adapter is an expected result. The supplied test and model programs come from the author's prior supplementary F277 materials, relocated here with their original entry points.
