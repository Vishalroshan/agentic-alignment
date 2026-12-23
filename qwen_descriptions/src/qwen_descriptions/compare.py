"""Run the zero-shot VLM comparison end to end, then write the report.

    aa-vlm-compare                               # all models, E1 E2 E3, every manifest clip
    aa-vlm-compare --models hulumed --configs E3

Each model runs in its own conda environment and process (one model in GPU memory at a time);
cached responses are skipped, so an interrupted run resumes where it stopped.
"""
import argparse
import os
import subprocess

from .infer import MODELS
from .inputs import CONFIGS
from .report import write


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="*", default=list(MODELS))
    p.add_argument("--configs", nargs="*", default=list(CONFIGS))
    p.add_argument("--clips", nargs="*", default=[])
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--out-root", default="outputs/vlm_comparison/v1")
    p.add_argument("--conda", default=os.environ.get("CONDA_EXE", os.path.expanduser("~/miniconda3/bin/conda")))
    a = p.parse_args()
    for m in a.models:
        cmd = [a.conda, "run", "--no-capture-output", "-n", MODELS[m]["env"], "python", "-m", "qwen_descriptions.infer",
               "--model", m, "--out-root", a.out_root, "--configs", *a.configs]
        cmd += ["--clips", *a.clips] if a.clips else []
        cmd += ["--retry-failed"] if a.retry_failed else []
        print(" ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode:
            print(f"{m}: process exited with an error (see above); continuing with the remaining models", flush=True)
    print(write(a.out_root))


if __name__ == "__main__":
    main()
