---
public: true
published: true
title: Project
---

# Project

Your team builds an app on LFM3-1.7B, a small language model, and improves it step by step. You compare each version with the one before on your own evaluation set: a fixed list of inputs and expected answers so every version is scored the same way.

## Teams

The project is done in teams; quizzes and hands-on exercises are individual. Because final presentations must fit in one class, there are at most 8 teams. Team size is the number of students divided by 8, rounded up, with at least 3 per team (for example, 30 students make teams of 4).

The Week 2 work session has time to brainstorm ideas and find teammates. In Week 3 you confirm your team yourselves and submit a one-page project proposal.

## Choose a task

Liquid AI builds LFM3 to be fine-tuned for specialized uses, and notes that larger models still do better on tasks that need a lot of knowledge and on agentic coding. Pick a narrow task. Images and audio are not required.

## Versions and milestones

| Milestone | Week | What you show |
|---|---|---|
| MS1 | 4 (Feb 11) | v1: an app that uses prompts only, and an evaluation set |
| MS2 | 7 (Mar 4) | v2: the model fine-tuned with SFT, and a table comparing v1 and v2 |
| MS3 | 9 (Mar 25) | A minimum working product |
| MS4 | 12 (Apr 15) | v4: the app with retrieval (RAG) added |

Fine-tuning is worth the work only if it beats prompting. MS2 requires the comparison table against the prompt-only v1 so you can show that.

## Template repository

Each team creates its repository on GitHub from the course template (the link will be posted here). Keep your code and results in this layout and update it at every milestone:

* `app/`: the app, already tested on the supported deployment path.
* `train/`: Slurm job scripts and the LoRA fine-tuning script.
* `eval/`: the evaluation set and the script that makes the comparison table.
* `skills/`: system prompts, skills, and guardrails.
* `CLAUDE.md`: notes for your AI agent (the HPC cluster, Slurm, and the folder layout).
* `MILESTONES.md`: the checklist for each milestone, which the TA uses for grading.
* `.env.example`, `.gitignore`: keep your API key out of Git.

## Submit a milestone

The TA checks your repository at a Git tag (`ms1`, `ms2`, `ms3`, or `ms4`). Tag the commit you want graded and push the tag:

```bash
git tag ms1
git push origin ms1
```

GitHub push protection is on: a push that contains an API key is blocked.

## Where the app runs

You can deploy anywhere: in the browser, on your own computer, on Google Colab, or as a marimo notebook. We support one of these paths, to be announced in Week 1. Other paths are fine if they work, but we cannot help you with them.
