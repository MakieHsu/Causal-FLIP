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
