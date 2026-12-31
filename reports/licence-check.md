# Licence check before publishing the PAA head (31 Dec 2026)

Not legal advice. What the sources say, and what is still open.

## R2PPE

- Zenodo record https://zenodo.org/records/13851664, "R2PPE: Resuscitation Room Personal Protective Equipment Dataset", DOI 10.5281/zenodo.13851664, v1, 27 Sep 2024. Its licence field reads "Creative Commons Attribution Non Commercial 4.0 International" (CC BY-NC 4.0).
- The record says nothing about training models or sharing trained weights.
- Not yet read: the Scientific Data paper (DOI 10.1038/s41597-024-04355-0; PMC11742010), whose usage notes and consent statement may add terms. Both pages refused automated fetching; read them in a browser.

## Ultralytics

- Ultralytics states that all models trained with its code are AGPL-3.0 by default, that training on your own data does not change this, and that modified or fine-tuned weights are among what must be released. It sells an Enterprise licence for anyone who does not want those terms (https://www.ultralytics.com/license, https://www.ultralytics.com/blog/yolo-training-data-dataset-license).
- Whether weights are copyrightable derivative works at all is contested (e.g. https://github.com/ultralytics/ultralytics/issues/2129); Ultralytics' reading is the company's, not settled law.

## Creative Commons on models trained on NC data

- CC's guidance (https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/) is that to honour an NC licence, every stage should stay non-commercial, including distributing the model. CC itself calls this a conservative reading, and notes that the licence applies only where copyright permission is needed, which varies by country.
- Whether trained weights are "Adapted Material" under CC BY-NC is not settled.

## The conflict

AGPL-3.0 (section 10) forbids adding further restrictions, and CC BY-NC asks that use stay non-commercial. Releasing these weights "under AGPL-3.0, non-commercial only" may therefore not be a coherent licence.

## Options

1. **Publish no weights:** release the code, the write-up and the recipe (AGPL-3.0). Anyone with R2PPE can retrain the head in about 30 minutes on a laptop GPU. This avoids the conflict.
2. **Ask R2PPE's authors** whether they allow sharing models trained on R2PPE, and on what terms; then publish under AGPL-3.0 with their terms stated in the card.
3. **Publish under AGPL-3.0 with a notice** that the training data is CC BY-NC 4.0 and the model is meant for non-commercial research. This is the common practice, but it leaves the conflict unresolved.
