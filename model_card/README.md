---
library_name: sklearn
pipeline_tag: tabular-classification
language:
- en
tags:
- credit-risk
- calibration
---

# Five-year SBA charge-off risk

## Model and intended use

A regularized logistic model uses origination-related variables in public SBA 7(a) records. A fixed log-amount effect and term trend are supplemented by training-derived amount bands and indicators for frequent terms. The model supports retrospective coursework on temporal transfer.

## Training and evaluation

The official September 30, 2026 SBA release supplies the outcome. A recorded charge-off within five calendar years of first disbursement is positive. The model uses C = 0.1 and refits on 2010–2013 loans. The independent calibration cohort is 2014. Among 72,073 later loans disbursed from January 2020 through September 2021, 1,908 recorded an event. Raw AP was 0.3377, Brier score was 0.02016, and the top 7,208 scores contained 1,593 events.

## Limitations

A single retrospective snapshot cannot establish the approval-date value of the recorded term. Business-age categories changed across cohorts. Coverage is restricted to approved and disbursed loans; demographic subgroup performance was not evaluated. The scores lack validation for live lending or individual approval decisions. The amount-band and term-indicator comparisons were added as exploratory follow-ups.

## Reproduction and documentation

See the project notebook and the encoding comparison, category audit, calibration results, and risk profile under `results/`. This card follows the [Hugging Face model card guidance](https://huggingface.co/docs/hub/model-cards).
