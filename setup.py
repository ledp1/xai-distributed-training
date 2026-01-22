"""Setup script for xai-distributed-training."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="xai-distributed-training",
    version="0.1.0",
    author="Your Name",
    description="High-performance distributed training framework for reasoning models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "jax>=0.4.23",
        "jaxlib>=0.4.23",
        "flax>=0.8.0",
        "optax>=0.1.7",
        "numpy>=1.24.0",
        "datasets>=2.14.0",
        "tokenizers>=0.15.0",
        "wandb>=0.15.0",
        "tensorboard>=2.14.0",
        "tqdm>=4.66.0",
        "pyyaml>=6.0",
        "einops>=0.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-xdist>=3.3.0",
            "black>=23.0.0",
            "ruff>=0.1.0",
        ],
    },
)
