---
public: true
published: true
title: Schedule
---

# Schedule

Tuesday is the lecture; Thursday is the work session. Most work sessions start with a 10-minute paper quiz on Tuesday's lecture, and in milestone weeks the last 20 minutes are live demos. Week 1 is not graded.

| Week | Dates | Lecture (Tuesday) | Work session (Thursday) | Milestone |
|---|---|---|---|---|
| 1 | Jan 19, 21 | Overview. Running an LLM | Environment setup (recorded) | |
| 2 | Jan 26, 28 | Prompt design. When too many instructions hurt | Review of Week 1 (10 min). Brainstorm ideas and find teammates | |
| 3 | Feb 2, 4 | Context engineering, skills, guardrails | Confirm your team. Submit a one-page project proposal | |
| 4 | Feb 9, 11 | Prompt optimization with evolutionary computation | Evolve a skill, with your evaluation set as the fitness | MS1 |
| 5 | Feb 16, 18 | Supervised fine-tuning (SFT), LoRA and PEFT. Slurm basics | Train a small LoRA on LFM3-1.7B | |
| 6 | Feb 23, 25 | Making training data. Distillation as data generation | Fine-tune on your own task | |
| 7 | Mar 2, 4 | Quantization | Compare v1 and v2 on your evaluation set | MS2 |
| | Mar 6 to 14 | Spring break | | |
| 8 | Mar 16, 18 | KV cache and inference speed | Deploy the quantized model. Measure memory and latency | |
| 9 | Mar 23, 25 | Midterm presentations | Polish and demo | MS3 |
| 10 | Mar 30, Apr 1 | Embeddings, vector search, CLIP | Add retrieval (RAG) | |
| 11 | Apr 6, 8 | Inside the Transformer, with SmolLM2-135M | Evaluate your RAG | |
| 12 | Apr 13, 15 | Reinforcement learning and reward design | Optional: GRPO with verifiable rewards | MS4 |
| 13 | Apr 20 | A map of training methods, and how to choose | No class on Apr 22 (Passover) | |
| 14 | Apr 27, 29 | Course review | Polish | |
| 15 | May 4 | Final presentations, 10 minutes per team | | Final |

The final report and peer evaluation are due Monday, May 10.

## Milestones

* **MS1 (Week 4, Feb 11):** v1, an app that uses prompts only, and an evaluation set.
* **MS2 (Week 7, Mar 4):** v2, the model fine-tuned with SFT, and a table comparing v1 and v2.
* **MS3 (Week 9, Mar 25):** A minimum working product.
* **MS4 (Week 12, Apr 15):** v4, the app with retrieval (RAG) added.

See [Project](project.md) for how to submit and [Grading](grading.md) for how milestones are graded.

## Terms used above

* **SFT (supervised fine-tuning):** trains a model on input and answer pairs.
* **LoRA and PEFT (parameter-efficient fine-tuning):** train a small add-on instead of the whole model.
* **Slurm:** the job queue on the HPC cluster. You submit a script, and it runs when a GPU is free.
* **Distillation:** uses a large model to write training data for a small one.
* **Quantization:** stores the weights with fewer bits so the model takes less memory.
* **KV cache:** keeps past results inside the model so it does not redo them for each new word.
* **RAG (retrieval-augmented generation):** looks up documents and puts them in the prompt.
* **GRPO:** a reinforcement learning method that trains the model on rewards a program can check.
