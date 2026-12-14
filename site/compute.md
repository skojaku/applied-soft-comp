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

OpenHPC is Binghamton's shared GPU cluster, run by Watson Computing. Anyone with a Binghamton account can use it right away, with no access request needed. It has two GPU nodes, each with two NVIDIA Tesla T4 GPUs (16 GB per GPU), which is enough for fine-tuning and testing small models. Because it runs on repurposed hardware, uptime is best effort and it may occasionally be down. For issues, contact Phillip Valenta (`pvalenta@binghamton.edu`).

To connect, turn on the [Binghamton VPN](https://www.binghamton.edu/its/about/teams/operations-infrastructure/network_administration/connecting_from_off_campus-ssl-vpn/) first (server `buvpn.binghamton.edu`, group `BU-VPN`; requires [2FA](https://binghamton.teamdynamix.com/TDClient/45/Portal/KB/ArticleDet?ID=393)), then run:

```bash
ssh <your_username>@openhpc.binghamton.edu
```

Log in with your Binghamton password, or set up [SSH keys](ssh-keys.md) to sign in without typing it every time.

Jobs run through the Slurm job scheduler. The template repository includes an AI skill that manages the job queue for you, or you can submit jobs manually.

### Molab and Colab

[Molab](https://molab.marimo.io/notebooks) is a cloud-based notebook environment that offers free access to GPUs. 
It is a great option for students who want to test a model and learns how it works. 

[Google Colab](https://colab.research.google.com/) is another cloud-based notebook environment that offers free access to GPUs.


## Python environment

Keep each project's dependencies in its own virtual environment. See [Virtual environment](virtual-environment.md) for setting up `pixi` on your laptop and OpenHPC.

## LLM agents

### API 

We provide a personal API keyh for each student for learning and project purposes. We offer a single model called `pony'. Pony is a model that is at least as capable as GLM 5.3 (the backend model might change based on the usage and capabailities). Note that there is a usage limit in place for each key, which won't last when ussing the model normally. The usage will be reset every week. 

**Never commit your key.** Copy `.env.example` to `.env` and put your key there; `.gitignore` keeps `.env` out of Git. The skills and templates work with any model on the endpoint.

### Recommended tools 

You can use whatever tools you like to leverage the API. Here are some (biased) recommendations: 

1. [Mono Pi](https://pi.dev/) is a minimalistic herness that you can customize to your needs. A key advantage is that it is light-weighted that works well with small open-source models, along with the customizability. See [the video](https://youtu.be/RjfbvDXpFls?si=saOBc4FwQlqARWCP) for the philosophical background. 

2. [OpenCode](https://opencode.ai/) is another open-source herness that can work well with small open-source models. It offers customizability and user-friendly interface. 

3. [Roo Code (VS code)](https://roocodeinc.github.io/Roo-Code/) if you are familiar with VS code and want to use LLMs in your VS code environment. Roo Code is a VS code extension and you can set the API key in the settings. 

