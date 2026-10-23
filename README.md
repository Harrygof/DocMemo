![DocMemo Logo](figures/logo.png)

# DocMemo: Dynamic Evidence Discovery via Probabilistic Memory-Guided Retrieval for Multi-Modal Document Understanding

[![arXiv](https://img.shields.io/badge/arXiv-2608.07067-b31b1b.svg)](https://arxiv.org/abs/2608.07067)

![DocMemo Method](figures/method.png)

DocMemo is a memory-guided framework for multimodal question answering over long documents. It overcomes the limitations of static page retrieval and unstructured cross-round context accumulation by organizing document exploration into three complementary memory components:

- **Document Schema Memory** — captures query-independent document structure, topics, and global semantics.
- **Page Belief Memory** — maintains dynamically updated relevance estimates for candidate pages through Bayesian belief updating, Thompson sampling, and spatial proximity propagation.
- **Question Episodic Memory** — records query-specific evidence, intermediate findings, and reasoning trajectories across retrieval rounds.

This structured design enables DocMemo to iteratively refine its search strategy, recover from early retrieval errors, and integrate sparse evidence distributed across long documents. DocMemo further supports adaptive-granularity evidence access, supplementing page-level retrieval with fine-grained visual information when needed. Experiments across multiple long-document understanding benchmarks demonstrate state-of-the-art performance over strong static and iterative retrieval baselines.

> **Code release.** A partial implementation is currently available. The complete codebase is being cleaned up and will be released in a future update.

## Experimental Results

The figure below highlights the main experimental results of DocMemo across representative benchmarks.

![DocMemo Method](figures/results.png)

## Citation

If you find our work useful, please consider citing:

```bibtex
@article{yao2026docmemo,
  title={DocMemo: Dynamic Evidence Discovery via Probabilistic Memory-Guided Retrieval for Multi-Modal Document Understanding},
  author={Yao, Hanshu and Zhong, Janfeng and Lian, Niu and Wang, Jinpeng},
  journal={arXiv preprint arXiv:2608.07067},
  year={2026}
}
```
