<div align="center">

<img src="assets/fingerprint.svg" width="206" alt="A blue model fingerprint with an orange band representing a change in source evidence">

# Causal-FLIP

**On the Causality of Generative Model Fingerprints: From Source Attribution to Intervention**

Chi Liu · Hui Xu · Sheng Shen · Huajie Chen · Congcong Zhu<br>
Tianqing Zhu · Wanlei Zhou · Youyang Qu · Longxiang Gao

**Grinlab** · Faculty of Data Science, City University of Macau<br>
澳门城市大学数据科学学院

[Interactive illustration](#interactive-illustration) · [Research question](#research-question) · [BibTeX](citation.bib) · [Copyright](COPYRIGHT.md)

</div>

## Research question

Can an image lead a verifier to name a generator that never produced it?

Causal-FLIP stands for **Fingerprint Learning and Intervention for Provenance**. An encoder reads recurring source traces for attribution. A conditional flow editor changes the fingerprint condition while keeping the content code and initial noise fixed. A second verifier tests how the edit affects attribution.

A new source label can coexist with traces of the original generator. This distinction motivates a controlled study in which the intended change is known and the residual pattern can be examined directly.

## Interactive illustration

Open [`index.html`](index.html) in a browser from a local copy of this repository. The page runs offline. No installation or account is required.

| Operation | Starting point | At full strength |
| --- | --- | --- |
| Fingerprint injection | An unmarked scene | A selected pattern appears. |
| Source anonymization | A scene with a source pattern | All four patterns contribute equally. |
| Source manipulation | A scene with a source pattern | A different reference pattern replaces the original. |

Select **Manipulation** and switch to **Trace only**. Move **Edit strength** from minimum to maximum to compare the original and target patterns. Then select **Anonymization** to see how a balanced mixture can retain a contribution from the original pattern.

The browser draws every landscape and texture locally. The bars represent known mixing coefficients in this illustration. The page does not run a trained generator or verifier, accept uploads or send visitor images anywhere. This repository contains the project page and its illustration. Research data, experiment logs, training code, model weights and the paper PDF are excluded.

## Four security tasks

<p align="center"><img src="assets/figure-1.png" width="520" alt="Four security tasks for model fingerprints, shown in Figure 1 of the paper"></p>

**Figure 1.** Attribution reads the fingerprint. Anonymization uses a balanced condition, injection uses a target prototype, and manipulation uses a reference from the target source. The historical source and the verifier's prediction can differ.

The editor takes the same initial noise and content code as the paired reconstruction. Equation (3) changes the fingerprint condition to $z'_f$.

$$
x^{\mathrm{cf}}=G_\theta(\xi_{\mathrm{obs}},z_c,z'_f).
$$

### Theoretical analysis

**Content leakage · Eq. (14).** Assume that the content code determines the attribute $C$ and that $I(Z_f;Z_c)\leq\delta$. Attribution error $p_e$ enters the bound on leakage averaged within sources through $\beta(p_e)=h_2(p_e)+p_e\log(K_{\mathrm{cls}}-1)$.

$$
I(Z_f;C)\leq\delta,\qquad I(Z_f;C\mid S)\leq\delta+\beta(p_e).
$$

**Attribution stability · Eq. (17).** For a nearest-center classifier with conditionally sub-Gaussian deviations, the bound compares the minimum separation $\Delta$ between source centers with the directional noise scale $\sigma_f$.

$$
\Pr(\widehat S\ne S)\leq\min\left\lbrace 1,(K_{\mathrm{cls}}-1)\exp\left(-\frac{\Delta^2}{8\sigma_f^2}\right)\right\rbrace.
$$

**Target attribution · Eq. (20).** Let $\epsilon_{\mathrm{ref}}$ bound the distance from the selected code to the target center and $\epsilon_{\mathrm{gen}}$ bound the distance from the recovered fingerprint to the selected code. The following condition suffices for the target to be the unique nearest center.

$$
\Delta>2(\epsilon_{\mathrm{ref}}+\epsilon_{\mathrm{gen}}).
$$

## Citation

```bibtex
@unpublished{liu2026causalflip,
  title  = {On the Causality of Generative Model Fingerprints: From Source Attribution to Intervention},
  author = {Liu, Chi and Xu, Hui and Shen, Sheng and Chen, Huajie and Zhu, Congcong and Zhu, Tianqing and Zhou, Wanlei and Qu, Youyang and Gao, Longxiang},
  note   = {Research manuscript},
  year   = {2026}
}
```

## Project information

Grinlab, Faculty of Data Science, City University of Macau<br>
澳门城市大学数据科学学院

Collaborating institutions include Torrens University Australia and Qilu University of Technology (Shandong Academy of Sciences).

© 2026 The Causal-FLIP authors. All rights reserved. See the [copyright notice](COPYRIGHT.md).
