# SSIE 541 Applied Soft Computing 

- [Course website](https://skojaku.github.io/applied-soft-comp)
- [Syllabus](docs/syllabus/syllabus.pdf)
- [Exam Sampler](https://github.com/skojaku/applied-soft-comp/tree/master/docs/exam/exam-sampler)
- [Exercise Answer](https://github.com/skojaku/applied-soft-comp/tree/answer/notebooks)

# Course website

The website is built from `site/` by [foliate](https://github.com/skojaku/foliate), with the same theme as the lab wiki. Anyone can open it. A push to `master` that changes `site/` deploys it to GitHub Pages (`.github/workflows/deploy-site.yml`). Every page needs `public: true` and `published: true` in its frontmatter.

Preview it on your computer before you push:

```bash
tools/preview_site.sh        # http://localhost:8000, rebuilds when you save
```

The old Quarto lecture notes (`docs/lecture-note/`) are no longer served. Their last build is kept in the `gh-pages` branch.

# Set up the environment

You will need to set up an environment to complete this course. You can use [Anaconda](https://www.anaconda.com/products/distribution) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) to set up the environment. The Python packages required for this course are listed in [Environment file](environment.yml), which can be automatically installed with Anaconda or Miniconda.


