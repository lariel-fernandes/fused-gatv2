# Development Support

## Prerequisites
- uv
- gcc
- clang-format

## Recommended Packages
- cuda 13.x (must match the major version of the CUDA build of the locked torch)
- texlive-latex-base and texlive-latex-extra

## Install
Lock and synchronize Python packages at `.venv`:
```bash
uv sync
```

## Run standalone CUDA program
```bash
make clean compile run
```
- Run `make help` for details

## Debug standalone CUDA program
```bash
make clean debug
```
- Then use the NVIDIA debugger extension in VS code with the respective launch configuration.

## Generate stubs
```bash
.venv/bin/python -c '
import torch
import pybind11_stubgen;

pybind11_stubgen.main(["fused_gatv2._impl", "-o", "src"]);
'
```

## Test
```bash
.venv/bin/python -m pytest ./src/tests
```

## Evaluate
Compare outputs and execution times with PyG:
```bash
.venv/bin/python -m fused_gatv2.eval.main --profile quick
```
- Run with `--help` for all profiles
- Reports are saved to `data/`

## Lint/Format
Python:
```bash
.venv/bin/python -m ruff format
.venv/bin/python -m ruff check --fix
```

C++/CUDA:
```bash
find src -o -name "*.cpp" -o -name "*.h" -o -name "*.cu" | xargs clang-format -i
```
