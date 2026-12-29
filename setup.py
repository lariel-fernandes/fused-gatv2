# fmt: off
import itertools
import os
import typing
from pathlib import Path
from typing import NamedTuple, ForwardRef

import cutlass_library
import torch.utils.cpp_extension
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, CppExtension, BuildExtension as BaseBuildExtension


class EnvVars(NamedTuple):
    """Environment variables with defaults."""

    FUSED_GATV2_DEBUG_MODE: bool      = "false"       # Build with debug flags
    FUSED_GATV2_CUDA_ARCH:  list[str] = "native"      # Comma-separated CUDA architectures (e.g.: 75,86 or native)
    FUSED_GATV2_NUM_HEADS:  list[int] = "1,2,4,8"     # Comma-separated options for the number of attention heads
    FUSED_GATV2_HEAD_DIMS:  list[int] = "8,16,32,64"  # Comma-separated options for the output feature dimension


def load_env_vars() -> EnvVars:
    """Load environment variables for build configuration."""
    env_vars = EnvVars()

    for key, _type in EnvVars.__annotations__.items():
        _type = eval(_type.__forward_arg__) if isinstance(_type, ForwardRef) else _type
        val = os.environ.get(key) or EnvVars._field_defaults[key]
        print(key, _type, val)

        if typing.get_origin(_type) == list:
            val = val.split(",")
            if typing.get_args(_type) == (int,):
                val = [int(x) for x in val]

        if _type == bool:
            val = val.lower() in ("1", "true", "yes")

        env_vars = env_vars._replace(**{key: val})

    return env_vars


def get_cuda_arch_flags(archs: list[str]) -> list[str]:
    """Convert architecture list to nvcc flags."""
    return ["-arch=native"] if archs == ["native"] else [
        f"-gencode=arch=compute_{arch_num},code=sm_{arch_num}"
        for arch_num in [arch.split("_")[-1] for arch in archs]
    ]


def find_sources(path: str, source_file_types: set[str]) -> list[str]:
    """Find all source files recursively"""
    return [
        str(os.path.join(root, file))
        for root, dirs, files in os.walk(path)
        for file in files
        if any(file.endswith(x) for x in source_file_types)
        and not "test" in file
    ]


def find_cuda_home() -> str | None:
    """Find CUDA Toolkit installation directory."""
    for path in [
        os.environ.get("CUDA_HOME"),
        os.environ.get("CUDA_PATH"),
        "/usr/local/cuda",
        "/usr/lib/cuda",
        "/opt/cuda",
    ]:
        if path and os.path.isdir(path):
            return path


def get_macros(opts: EnvVars) -> list[tuple[str, str | None]]:
    """Generate macros from build options."""
    return [
        ("GATV2_NUM_HEADS_CASES(lambda)", " ".join([
            f"case {num_heads}: {{ constexpr int NUM_HEADS = {num_heads}; return lambda(); }};"
            for num_heads in opts.FUSED_GATV2_NUM_HEADS
        ])),
        ("GATV2_HEAD_DIM_CASES(lambda)", " ".join([
            f"case {head_dim}: {{ constexpr int HEAD_DIM = {head_dim}; return lambda(); }};"
            for head_dim in opts.FUSED_GATV2_HEAD_DIMS
        ])),
    ]


def get_generated_files(opts: EnvVars) -> list[tuple[str, str]]:
    """Get codegen files for build options."""
    return [
        ("gatv2_template_instances.gen.inc", "\n".join([
            "INSTANTIATE_GATV2_ALL_TYPES(%s, %s)" % values
            for values in itertools.product(
                opts.FUSED_GATV2_NUM_HEADS,
                opts.FUSED_GATV2_HEAD_DIMS,
            )
        ])),
    ]


build_options = load_env_vars()

if cuda_available := (cuda_home := find_cuda_home()) is not None:
    os.environ["CUDA_HOME"] = torch.utils.cpp_extension.CUDA_HOME = cuda_home


class BuildExtension(BaseBuildExtension):
    """Custom build extension command."""

    def run(self):
        # Absolute, since ninja compiles from a different working directory
        gen_path = Path(self.build_temp).resolve() / "codegen"
        gen_path.mkdir(parents=True, exist_ok=True)

        macros = get_macros(build_options)

        for file_name, content in get_generated_files(build_options):
            (gen_path / file_name).write_text(content)

        for ext in self.extensions:
            ext.define_macros += macros
            ext.include_dirs.append(str(gen_path))

        super().run()


setup(
    cmdclass={
        "build_ext": BuildExtension,
    },
    ext_modules=[
        (CUDAExtension if cuda_available else CppExtension)(
            name="fused_gatv2._impl",
            sources=find_sources(
                path="src/fused_gatv2/__impl",
                source_file_types={".cpp", ".cu"} if cuda_available else {".cpp"},
            ),
            include_dirs=list(filter(bool, [
                os.path.join(os.path.dirname(cutlass_library.__file__), "source", "include") if cuda_available else None,
            ])),
            extra_compile_args={
                "cxx": ["-std=c++20"] +
                       (["-g", "-O0"] if build_options.FUSED_GATV2_DEBUG_MODE else ["-O3"]),
                "nvcc": ["-std=c++20"] +
                        get_cuda_arch_flags(build_options.FUSED_GATV2_CUDA_ARCH) +
                        (["-g", "-G", "-O0"] if build_options.FUSED_GATV2_DEBUG_MODE else ["-O3", "--use_fast_math"]),
            },
            runtime_library_dirs=[
                *torch.utils.cpp_extension.library_paths(),
            ],
            define_macros=list(filter(bool, [
                ("WITH_CUDA", None) if cuda_available else None,
            ])),
        ),
    ],
)
