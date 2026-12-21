#!/usr/bin/env -S colab run --gpu T4
"""Verifica GPU, VRAM, PyTorch, CUDA e disco no runtime do Colab."""

import platform
import shutil
import subprocess
import sys


def main() -> None:
    print(f"Python:   {sys.version.split()[0]} ({platform.platform()})")

    disk = shutil.disk_usage("/content")
    gb = 1024**3
    print(
        f"Disco:    {disk.free / gb:.1f} GB livres / {disk.total / gb:.1f} GB totais (/content)"
    )

    try:
        import torch

        print(f"PyTorch:  {torch.__version__}")
        print(f"CUDA:     {torch.version.cuda} (disponivel={torch.cuda.is_available()})")
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                vram_gb = props.total_memory / gb
                print(f"GPU [{idx}]:  {props.name} ({vram_gb:.1f} GB VRAM)")
    except ImportError:
        print("PyTorch:  nao instalado")

    if shutil.which("nvidia-smi"):
        print("\n--- nvidia-smi ---")
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            check=False,
        )


if __name__ == "__main__":
    main()
