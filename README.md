# History-Augmented Contrastive Learning With Soft Mixture of Experts for Blind Super-Resolution of Planetary Remote Sensing Images(HAC-MoE)

This repository is the official PyTorch implementation of HAC-MoE.
------------------------------------------------------------------

> Blind Super-Resolution (BSR) in planetary remote sensing constitutes a highly ill-posed inverse problem, characterized by complex, unknown degradation patterns and a complete absence of ground-truth supervision. Existing unsupervised approaches often struggle with optimization instability and distribution shifts, relying on greedy strategies or generic priors that fail to preserve distinct morphological semantics. To address these fundamental challenges, we propose History-Augmented Contrastive Mixture of Experts (HAC-MoE), a novel unsupervised framework that decouples kernel estimation from image reconstruction without external kernel priors. The framework is founded on three key innovations: (1) A Contrastive Kernel Sampling mechanism that mitigates the distribution bias inherent in random Gaussian sampling, ensuring the generation of physically plausible kernel priors via similarity-based manifold constraints; (2) A History-Augmented Contrastive Learning strategy that leverages historical model states as negative self-priors. We provide a theoretical analysis demonstrating that this mechanism induces strong convexity in the feature space, thereby stabilizing the unsupervised optimization trajectory and preventing overfitting; and (3) A Morphology-Aware Soft Mixture-of-Experts (MA-MoE) estimator that dynamically modulates spectral-spatial features to adaptively reconstruct diverse planetary topographies. To facilitate rigorous evaluation, we introduce Ceres-50, a benchmark dataset encapsulating diverse geological features under realistic degradation simulations. Extensive experiments demonstrate that HAC-MoE achieves state-of-the-art performance in reconstruction quality and kernel estimation accuracy, offering a robust solution for scientific observation in data-sparse extraterrestrial environments.

<figure>
  <img src="Figures/workflow.png"  width="700">
  <figcaption><b></b> The structure of History-Augmented Contrastive Blind Super-Resolution (HACRSR) </figcaption>
</figure>

## Ceres-50 datasets can be downloaded [here](https://github.com/2333repeat/Ceres-50).

## Environments Preparation

```bash
conda create -n HAC-MoE
conda activate HAC-MoE
pip install -r requirements.txt
```

## Quick Run HAC-MoE

Due to memory limitation, we have upload part dataset. To run the code without preparing data, run this command:

```bash
cd HAC-MoE
python main.py --model HAC-MoE --sf 2 --dataset Ceres50
```

---

## Run HAC-MoE

To run HAC-MoE on your own dataset

```bash
cd HAC-MoE
python main.py --model HAC-MoE --sf 2 --dataset example
```

## Acknowledgement

The codes are based on [FKP](https://github.com/JingyunLiang/FKP), [MLMC](https://github.com/XYLGroup/MLMC), [FDConv](https://github.com/Linwei-Chen/FDConv), [MCLIR](https://github.com/Aitical/MCLIR), [DDSR](https://github.com/XYLGroup/DDSR)  and [BSRDM](https://github.com/zsyOAOA/BSRDM). Please also follow their licenses. Thanks for their great works.
