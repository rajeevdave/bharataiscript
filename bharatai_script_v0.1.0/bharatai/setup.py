"""BharatAI Script — Enterprise AI-Native Scripting Language."""
from setuptools import setup, find_packages

setup(
    name="bharatai-script",
    version="0.1.0",
    description="BharatAI Script — Enterprise AI-Native Scripting Language",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="BharatAI Script Team",
    license="MIT",
    python_requires=">=3.10",
    packages=find_packages(exclude=["tests*", "examples*"]),
    entry_points={
        "console_scripts": [
            "bharat=bharatai.cli:main",
        ],
    },
    extras_require={
        "anthropic": ["anthropic>=0.20.0"],
        "dev": ["pytest", "pytest-cov"],
    },
    classifiers=[
        "Development Status :: 2 - Pre-Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Software Development :: Interpreters",
    ],
)
