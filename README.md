<div align="center">

<img src="assets/fingerprint.svg" width="206" alt="A blue model fingerprint with an orange band representing a change in source evidence">

# Causal-FLIP

**On the Causality of Generative Model Fingerprints: From Source Attribution to Intervention**

Chi Liu<sup>1</sup> · Hui Xu<sup>1</sup> · Sheng Shen<sup>2</sup> · Huajie Chen<sup>1</sup> · Congcong Zhu<sup>1</sup><br>
Tianqing Zhu<sup>1</sup> · Wanlei Zhou<sup>1</sup> · Youyang Qu<sup>3</sup> · Longxiang Gao<sup>3</sup>

<sup>1</sup> Faculty of Data Science, City University of Macau<br>
<sup>2</sup> Torrens University Australia<br>
<sup>3</sup> Qilu University of Technology (Shandong Academy of Sciences)<br>
Corresponding author · Tianqing Zhu

Project page by **Grinlab** · 澳门城市大学数据科学学院

[Code](code/) · [Project page](https://makiehsu.github.io/Causal-FLIP/) · [Interactive illustration](#interactive-illustration) · [BibTeX](citation.bib) · [Copyright](COPYRIGHT.md)

</div>

## Research question

Can an image lead a verifier to name a generator that never produced it?

Causal-FLIP (**Fingerprint Learning and Intervention for Provenance**) models a generator's fingerprint as a latent property shared across its outputs. The trace varies from image to image. An encoder estimates a fingerprint code from a single image. The attribution head reads this code, and a conditional flow editor can replace it while keeping the content code and initial noise fixed.

In Table VII, the independently trained verifier FusionDetect assigns a source label to each edited image. Injection and manipulation are evaluated by the target hit rate. Anonymization is evaluated by the original-source exposure rate. These rates describe the edited images alone. A separate controlled study uses known patterns to measure how much of the original trace remains even when the target label is assigned.

## Code

The [Python implementation](code/) includes the fingerprint encoder, conditional flow model, two-stage training and evaluation scripts. The [setup guide](code/README.md) describes the input layout, commands and differences between this research snapshot and the manuscript. Start with the [two-stage configuration](code/configs/paper_protocol.yaml) and [training loop](code/train_protocol.py).

The research code retains its [CC BY-NC-SA 4.0 license](code/LICENSE). The [website notice](COPYRIGHT.md) applies to the project page and interactive illustration.

## Interactive illustration

Open [`index.html`](index.html) in a browser from a local copy of this repository. The page runs offline. No installation or account is required.

| Operation | Fingerprint condition in the paper (Table II) | Illustration at full strength |
| --- | --- | --- |
| Fingerprint injection | Pair a real image's content code with the target generator's training-set prototype. | A selected pattern appears in a scene with no added pattern. |
| Source anonymization | Pair a synthetic input's content code with the equally weighted mean of the enrolled synthetic source prototypes. The real-image class is excluded. | All four illustrative patterns contribute equally. |
| Source manipulation | Pair a synthetic input's content code with the fingerprint encoded from a reference image by a different generator. | The reference pattern replaces the original in the illustration. |

Select **Manipulation** and switch to **Trace only**. Move **Edit strength** from minimum to maximum to compare the original and target patterns. Then select **Anonymization** to see how a balanced mixture can retain a contribution from the original pattern.

The browser draws each landscape and mixes four synthetic patterns, A–D. The slider sets the mixture directly. The bars show the chosen weights, and the labels indicate the strongest pattern or a tie. These controls illustrate ideal edits. The learned editor can retain the original trace even when a verifier assigns the target label.

The illustration runs without a trained generator or verifier and accepts no uploads. The repository excludes research data, experiment logs, model weights and the manuscript PDF.

## Four security tasks

<p align="center"><img src="assets/figure-1.png" width="520" alt="Four security tasks for model fingerprints, shown in Figure 1 of the paper"></p>

**Figure 1.** Attribution reads the fingerprint. Anonymization uses a balanced condition, injection uses a target prototype, and manipulation uses a reference from the target source. The historical source and the verifier's prediction can differ.

The editor takes the same initial noise and content code as the paired reconstruction. Equation (3) changes the fingerprint condition to $z'_f$.

$$
x^{\mathrm{cf}}=G_\theta(\xi_{\mathrm{obs}},z_c,z'_f).
$$

### Theoretical analysis

**Content leakage · Eq. (14).** Assume that the content code determines the attribute $C$ and that $I(Z_f;Z_c)\leq\delta$. For a fixed attribution rule with at least two source classes, its error rate $p_e$ enters the bound on leakage averaged within sources through $\beta(p_e)=h_2(p_e)+p_e\log(K_{\mathrm{cls}}-1)$.

$$
I(Z_f;C)\leq\delta,\qquad I(Z_f;C\mid S)\leq\delta+\beta(p_e).
$$

**Attribution stability · Eq. (17).** Proposition 2 considers a rule that assigns each code to the nearest population mean. Under the conditional sub-Gaussian assumption in Eq. (16), the bound compares the minimum Euclidean distance $\Delta$ between these means with the directional noise scale $\sigma_f$.

$$
\Pr(\widehat S\ne S)\leq\min\left\lbrace 1,(K_{\mathrm{cls}}-1)\exp\left(-\frac{\Delta^2}{8\sigma_f^2}\right)\right\rbrace.
$$

**Target attribution · Eq. (20).** Under the same nearest-center rule, let $\epsilon_{\mathrm{ref}}$ bound the distance from the selected code to the target population mean and $\epsilon_{\mathrm{gen}}$ bound the distance from the recovered fingerprint to the selected code. The following condition suffices for the target to be the unique nearest center.

$$
\Delta>2(\epsilon_{\mathrm{ref}}+\epsilon_{\mathrm{gen}}).
$$

The converse need not hold. A target decision alone cannot establish that the editor recovered a particular reference fingerprint.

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

Project page © 2026 The Causal-FLIP authors. All rights reserved. See the [copyright notice](COPYRIGHT.md) and [research code license](code/LICENSE).
