<h2 align="center">
Beyond Token-Level Cross-Entropy: Fréchet Distributional Post-Training for Autoregressive Image Generation
</h2>

<p align="center">
  <a href="https://scholar.google.com/citations?user=tyYxiXoAAAAJ">Jinhua Zhang</a><sup>*</sup>,
  <a href="https://openreview.net/profile?id=~Yisong_Lin1">Yisong Lin</a><sup>*</sup>,
  <a href="https://scholar.google.com/citations?user=CsVTBJoAAAAJ">Wei Long</a>,
  <a href="https://scholar.google.com/citations?user=-kSTt40AAAAJ">Shuhang Gu</a><sup>†</sup>
</p>

<p align="center">
  University of Electronic Science and Technology of China
</p>

<p align="center">
  <sup>*</sup> Equal contribution &nbsp;&nbsp;
  <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2505.12742v3">
    <img src="https://img.shields.io/badge/arXiv-2505.12742-b31b1b.svg" alt="arXiv">
  </a>
  <a href="https://github.com/CVL-UESTC/FDPT-AR">
    <img src="https://img.shields.io/github/stars/CVL-UESTC/FDPT-AR?style=social" alt="GitHub stars">
  </a>
  <a href="https://huggingface.co/CVLUESTC/FDPT-AR">
    <img src="https://img.shields.io/badge/🤗%20Hugging%20Face-CVLUESTC%2FFDPT--AR-yellow" alt="Hugging Face">
  </a>
</p>

<p align="center">
  ⭐ If you find this work useful, please consider giving this repository a star!
</p>

---

## ✨ Key Contributions

- **Image-level post-training.** We optimize pretrained discrete autoregressive
  generators using an EMA-based Fréchet distributional objective without
  retaining cross-entropy.

- **Detached rollout context replay.** Model-generated rollouts provide
  inference-aligned replay contexts, reducing the mismatch introduced by
  teacher forcing.

- **Differentiable discrete decoding.** A probability-level straight-through
  estimator preserves hard argmax decoding in the forward pass while
  propagating image-level gradients through soft probabilities.

- **Plug-and-play improvement.** FDPT-AR improves LlamaGen, TiTok, GigaTok,
  and VAR without changing their architectures, parameter counts, or inference
  procedures.

<p align="center">
  <img src="asset/ema_fd_framework.png" width="90%" alt="FDPT-AR framework">
</p>

---

## 📩 Contact

For questions or collaborations, please contact
[Jinhua Zhang](mailto:jinhua.zjh@gmail.com) or
[Yisong Lin](mailto:yisongl164@gmail.com).
