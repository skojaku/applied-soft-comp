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

If you have a Binghamton account, you can use OpenHPC right away. You do not need to submit a request, get approval, or be added to an access list. Watson Computing runs the cluster.

The cluster has two GPU nodes (two separate machines in the cluster), and each node has 2 T4 GPUs with 16 GB of memory per GPU. That can handle one job on one small model. Note that the cluster is built from older machines that were repurposed, so uptime is best effort and it may be down sometimes. If you have questions, contact Watson Computing (Phillip Valenta, pvalenta@binghamton.edu).

To use OpenHPC, you need to connect to the Binghamton VPN first. Binghamton ITS has a [page](https://www.binghamton.edu/its/about/teams/operations-infrastructure/network_administration/connecting_from_off_campus-ssl-vpn/) about it. In short:

1. Go to [buvpn.binghamton.edu](https://buvpn.binghamton.edu), log in with your Binghamton username and password, and download Cisco Secure Client.
2. Install it, open it, and enter `buvpn.binghamton.edu` as the server. If it asks for a group, choose `BU-VPN`.
3. Log in with your Binghamton username and password. The second password is a 6-digit one-time code from your two-factor authentication (2FA) app. If you leave it empty, the code is sent to your email.

2FA must be set up before you can log in. See the [ITS guide](https://binghamton.teamdynamix.com/TDClient/45/Portal/KB/ArticleDet?ID=393). If it does not work, call the ITS Help Desk at 607-777-6420.

Once the VPN is on, open your terminal and type: 

```bash
ssh <your_username>@openhpc.binghamton.edu
```

Enter your Binghamton password when asked. If you don't want to type your password every time you log in, you can set up [SSH keys](ssh-keys.md), which let your computer verify who you are with a key file instead.

OpenHPC is a shared resource and there is a job scheduler in place, called Slurm. ZThe template repository has an AI skill that manages the job queue for you. You can of course manually submit jobs to the queue. 

### Molab and Colab

[Molab](https://molab.marimo.io/notebooks) is a cloud-based notebook environment that offers free access to GPUs. 
It is a great option for students who want to test a model and learns how it works. 

[Google Colab](https://colab.research.google.com/) is another cloud-based notebook environment that offers free access to GPUs.


## Python environment

Each project should have its own virtual environment, which is a separate folder that holds the Python packages for that project alone. Different projects often need different versions of the same package (for example, one project might need version 1 of a library while another needs version 2), and one shared Python setup cannot handle both. With a virtual environment, installing a package for one project won't break another, and your teammates can set up the exact same environment from a file.

We will use [uv](https://docs.astral.sh/uv/), a fast Python package manager that downloads and organizes your packages for you. It lists the packages your project needs in `pyproject.toml` and saves their exact version numbers in `uv.lock`. Commit both files to Git. Do not commit the `.venv/` folder, which holds the installed packages themselves, because anyone can rebuild it anytime.

If you don't have uv yet, you can install it with the command below. You don't need administrator permissions, so this works on both your laptop and OpenHPC:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Once uv is installed, go to your project folder and use these commands:

```bash
uv venv                       # create the virtual environment in .venv/
uv add <package>              # install a package and save it in pyproject.toml and uv.lock
uv sync                       # build the environment from uv.lock (for example, after cloning)
uv run python script.py       # run a command inside the environment
```

Note that `uv run` uses the virtual environment automatically without activating it first. Activating an environment tells your terminal to use `.venv/` by default, and you can of course do that by running `source .venv/bin/activate`. Use `uv pip install <package>` only for a quick one-off install, because it does not update `pyproject.toml` or `uv.lock`, so your teammates will not get that package.

Keep in mind that uv only installs Python packages. Some packages also need compiled libraries, which are non-Python tools built for your hardware (like CUDA for NVIDIA GPUs). Python's standard installer, `pip`, does not handle those well. If you ever run into that, [pixi](https://pixi.prefix.dev/) is a great option because it installs them from conda-forge, a community collection of prebuilt packages. You will not need pixi for the course exercises.

## LLM agents

### API 

We provide a personal API keyh for each student for learning and project purposes. We offer a single model called `pony'. Pony is a model that is at least as capable as GLM 5.3 (the backend model might change based on the usage and capabailities). Note that there is a usage limit in place for each key, which won't last when ussing the model normally. The usage will be reset every week. 

**Never commit your key.** Copy `.env.example` to `.env` and put your key there; `.gitignore` keeps `.env` out of Git. The skills and templates work with any model on the endpoint.

### Recommended tools 

You can use whatever tools you like to leverage the API. Here are some (biased) recommendations: 

1. [Mono Pi](https://pi.dev/) is a minimalistic herness that you can customize to your needs. A key advantage is that it is light-weighted that works well with small open-source models, along with the customizability. See [the video](https://youtu.be/RjfbvDXpFls?si=saOBc4FwQlqARWCP) for the philosophical background. 

2. [OpenCode](https://opencode.ai/) is another open-source herness that can work well with small open-source models. It offers customizability and user-friendly interface. 

3. [Roo Code (VS code)](https://roocodeinc.github.io/Roo-Code/) if you are familiar with VS code and want to use LLMs in your VS code environment. Roo Code is a VS code extension and you can set the API key in the settings. 

