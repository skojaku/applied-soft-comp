---
public: true
published: true
title: Models and compute
---

# Models and compute

## Models

| Use | Model | Why |
|---|---|---|
| Exercises and fine-tuning practice | LFM2-350M | Fast to run, so a mistake costs little |
| Final product | LFM2-1.2B | Strong enough for a real app |
| Lecture on Transformer internals | SmolLM2-135M | Standard Llama-style design, good for explaining the KV cache |

LFM2-350M and LFM2-1.2B are in the same family. A pipeline you build on the 350M model runs on the 1.2B model without changes. LFM2 mixes convolution layers with attention layers, so the lecture on Transformer internals uses SmolLM2 instead.

## HPC cluster

Heavy jobs run on the university's OpenHPC cluster, which has NVIDIA Tesla T4 GPUs. The T4 does not support bf16 (a 16-bit number format used in training) or FlashAttention 2 (a faster attention kernel). So fine-tuning in this course uses LoRA or QLoRA, and reinforcement learning is optional.

Jobs run through Slurm, the cluster's job queue. The template repository has a job script. You change only its parameters. `CLAUDE.md` in the template tells your AI agent how the cluster works.

## API keys

Each student gets a personal API key for an OpenAI-compatible endpoint. It serves models such as GLM 5.3 and DeepSeek Flash 4.1. Use it for studying and for your project. Each key has a usage limit.

Never commit your key. Copy `.env.example` to `.env` and put the key there. `.gitignore` keeps `.env` out of Git. The skills and templates work with any model on the endpoint.
