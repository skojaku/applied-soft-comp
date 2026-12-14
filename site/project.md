---
public: true
published: true
title: Project
---

# Project

Your team builds an app on LFM3-1.7B, a small language model, and improves it step by step. Each version is compared with the one before on your own evaluation set. An evaluation set is a fixed list of inputs and the answers you expect, so you can score each version the same way.

## Teams

The project is done in teams. Quizzes and hands-on exercises are individual. There are at most 8 teams, so the final presentations fit in one class. Team size is the number of students divided by 8, rounded up, with at least 3 per team. With 30 students, for example, teams have 4 people.

The Week 2 work session has time to brainstorm ideas and find teammates. In Week 3 you confirm your team yourselves and submit a one-page project proposal.

## Choosing a task

Pick a narrow task. Liquid AI, which makes LFM3, builds it to be fine-tuned for specialized uses. It notes that larger models still do better on tasks that need a lot of knowledge and on agentic coding. Images and audio are not required.

## Versions and milestones

| Milestone | Week | What you show |
|---|---|---|
| MS1 | 4 (Feb 11) | v1: an app that uses prompts only, and an evaluation set |
| MS2 | 7 (Mar 4) | v2: the model fine-tuned with SFT, and a table comparing v1 and v2 |
| MS3 | 9 (Mar 25) | A minimum working product |
| MS4 | 12 (Apr 15) | v4: the app with retrieval (RAG) added |

MS2 requires the comparison with the prompt-only v1. Fine-tuning is worth it only if it beats prompting, and the table is how you show that.

## Template repository

Each team creates its repository on GitHub from the course template. The link will be posted here. Keep your code and results in this layout and update it at every milestone.

| Path | What goes there |
|---|---|
| `app/` | The app, already tested on the supported deployment path |
| `train/` | Slurm job scripts and the LoRA fine-tuning script |
| `eval/` | The evaluation set, and the script that makes the comparison table |
| `skills/` | System prompts, skills and guardrails |
| `CLAUDE.md` | Notes for your AI agent: the HPC cluster, Slurm, the folder layout |
| `MILESTONES.md` | The checklist for each milestone. The TA grades with it |
| `.env.example`, `.gitignore` | Keep your API key out of Git |

## Submitting a milestone

Tag the commit you want graded and push the tag. Use `ms1`, `ms2`, `ms3` and `ms4`.

```bash
git tag ms1
git push origin ms1
```

The TA checks your repository as it is at the tag. GitHub push protection is on: a push that contains an API key is blocked.

## Where the app runs

You can deploy anywhere: in the browser, on your own computer, on Google Colab, or as a marimo notebook. We support one of these paths, to be announced in Week 1. Other paths are fine if they work, but we cannot help you with them.
