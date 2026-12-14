---
public: true
published: true
title: Models and compute
---

# Models and compute

## Models

We will use two small models in this course: [LFM3-1.7B](https://www.liquid.ai/blog/lfm3) and [SmolLM2-135M](https://github.com/huggingface/blog/blob/main/smollm.md). 
Both models are small enough to run on typical consumer devices. However, these small models are not as capable as the frontier models you often use in your work. Your challange is to build a reliable app that uses these small models. 

## Compute


### OpenHPC cluster

Binghamton has a cluster called OpenHPC, which is a shared resource accessible to all students and faculty. It has NVIDIA Tesla T4 GPUs, which are suitable for training and inference with small models.
This computer cluster is useful for training and testing your models, especially if you want to fine-tune them. 

Anyone with a Binghamton account can use it. No request or approval is needed, and there is no access list. Watson Computing runs the cluster.

There are two GPU nodes, and each node has 2 T4 GPUs with 16 GB of memory per GPU. This is enough for one job on one small model. The cluster is built from older machines that were redeployed, so uptime is best effort and it may be down. Questions go to Watson Computing (Phillip Valenta, pvalenta@binghamton.edu).

To access, open your terminal and type: 

```bash
ssh <your_username>@openhpc.binghamton.edu
```

Use your Binghamton password. To skip the password at every login, set up [SSH keys](ssh-keys.md). 

OpenHPC is a shared resource and there is a job scheduler in place, called Slurm. ZThe template repository has an AI skill that manages the job queue for you. You can of course manually submit jobs to the queue. 

### Molab and Colab

[Molab](https://molab.marimo.io/notebooks) is a cloud-based notebook environment that offers free access to GPUs. 
It is a great option for students who want to test a model and learns how it works. 

[Google Colab](https://colab.research.google.com/) is another cloud-based notebook environment that offers free access to GPUs.


## Python environment

Each project gets its own virtual environment: a folder that holds the Python packages for that project only. Projects need different versions of the same package, and one shared installation cannot satisfy both. With a virtual environment, installing a package for one project does not break another, and a teammate can recreate your environment from a file.

We use [uv](https://docs.astral.sh/uv/), a fast Python package manager. It records the packages in `pyproject.toml` and the exact versions in `uv.lock`. Commit both files. Do not commit the `.venv/` folder, which holds the packages themselves and can be recreated at any time.

If you do not have uv, install it. This works on your laptop and on OpenHPC, and it needs no admin rights:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, in your project folder:

```bash
uv venv                       # make the environment in .venv/
uv add <package>              # install a package and record it in pyproject.toml and uv.lock
uv sync                       # recreate the environment from uv.lock (for example, after cloning)
uv run python script.py       # run a command in the environment
```

`uv run` uses the environment without activating it. If you prefer to activate it, run `source .venv/bin/activate`. Use `uv pip install <package>` only for a one-off install, because it records nothing and a teammate will not get the package.

uv installs Python packages only. If a package needs compiled libraries that pip does not provide well (CUDA, for example), use [pixi](https://pixi.prefix.dev/), which installs them from conda-forge. You will not need it for the course exercises.

## LLM agents

### API 

We provide a personal API keyh for each student for learning and project purposes. We offer a single model called `pony'. Pony is a model that is at least as capable as GLM 5.3 (the backend model might change based on the usage and capabailities). Note that there is a usage limit in place for each key, which won't last when ussing the model normally. The usage will be reset every week. 

**Never commit your key.** Copy `.env.example` to `.env` and put your key there; `.gitignore` keeps `.env` out of Git. The skills and templates work with any model on the endpoint.

### Recommended tools 

You can use whatever tools you like to leverage the API. Here are some (biased) recommendations: 

1. [Mono Pi](https://pi.dev/) is a minimalistic herness that you can customize to your needs. A key advantage is that it is light-weighted that works well with small open-source models, along with the customizability. See [the video](https://youtu.be/RjfbvDXpFls?si=saOBc4FwQlqARWCP) for the philosophical background. 

2. [OpenCode](https://opencode.ai/) is another open-source herness that can work well with small open-source models. It offers customizability and user-friendly interface. 

3. [Roo Code (VS code)](https://roocodeinc.github.io/Roo-Code/) if you are familiar with VS code and want to use LLMs in your VS code environment. Roo Code is a VS code extension and you can set the API key in the settings. 

