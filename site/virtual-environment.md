---
public: true
published: true
title: Virtual environment
---

# Virtual environment

Each project should have its own virtual environment (an isolated folder holding the packages for that project alone) so different projects do not conflict and teammates can reproduce the exact same setup.

Different tools isolate different layers:

* `pip` and `uv` isolate Python packages only.
* `pixi` and `conda` isolate both Python packages and compiled non-Python libraries (such as CUDA).
* `Docker` isolates at the OS level, with higher storage and maintenance overhead.

Use **pixi** by default (or `conda` if you already know it). Use `uv` if you are sure a project only needs pure Python packages.

## Install pixi

You can install [pixi](https://pixi.prefix.dev/) without administrator permissions on both your laptop and OpenHPC:

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

On Windows, see the [pixi installation guide](https://pixi.prefix.dev/latest/installation/).

## Using pixi

`pixi` installs packages from conda-forge and PyPI. It records your project's dependencies in `pixi.toml` and pins exact versions in `pixi.lock`. Commit both files to Git, and do not commit `.pixi/` (the installed environment, which can be rebuilt anytime).

Inside your project folder, the main commands are:

```bash
pixi install                  # create the environment from pixi.toml / pixi.lock
pixi install --locked         # match pixi.lock exactly (e.g., after cloning a repo)
pixi add <package>            # add a package from conda-forge (preferred)
pixi add --pypi <package>     # add a package from PyPI if it is not on conda-forge
pixi run python script.py     # run a command inside the environment
pixi shell                    # open a shell with the environment activated
```

Use `pixi run` to execute commands without activating the environment first, or `pixi shell` to work inside it directly.
