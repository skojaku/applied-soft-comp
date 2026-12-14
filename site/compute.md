---
public: true
published: true
title: Models and compute
---

# Models and compute

## Models

The course uses two models: one for your exercises and app, and a standard Transformer for the lecture on model internals.

| Model | Use | Why |
|---|---|---|
| LFM3-1.7B | Exercises, fine-tuning, and the final product | Small enough to fine-tune on one GPU, strong enough for a real app |
| SmolLM2-135M | Lecture on Transformer internals | Standard Llama-style design, good for explaining the KV cache |

Using LFM3-1.7B for both the exercises and the final product means the pipeline you build in the exercises is the one your app uses. LFM3 mixes three kinds of layers: short convolutions, attention over a local window of 256 tokens, and attention over the whole text. Because it is not a standard Transformer, the lecture on Transformer internals uses SmolLM2-135M instead.

## HPC cluster

Heavy jobs run on the university's OpenHPC cluster, which has NVIDIA Tesla T4 GPUs. The T4 does not support bf16 (a 16-bit number format used in training) or FlashAttention 2 (a faster attention kernel), so fine-tuning in this course uses LoRA or QLoRA, and reinforcement learning is optional.

Jobs run through Slurm, the cluster's job queue. The template repository has a job script where you change only the parameters. `CLAUDE.md` in the template tells your AI agent how the cluster works.

## API keys

Each student gets a personal API key for an OpenAI-compatible endpoint serving models such as GLM 5.3 and DeepSeek Flash 4.1. Use it for studying and for your project. Each key has a usage limit.

**Never commit your key.** Copy `.env.example` to `.env` and put your key there; `.gitignore` keeps `.env` out of Git. The skills and templates work with any model on the endpoint.
