# Queens home-sale classifier glossary

These terms follow the supported-track requirements in the
[Assignment 3 instructions](https://github.com/bipin-a/aidi-1100-2026/blob/main/Assignments/Assignment3.md).
They define the assignment's labels and eligibility, not the student's still
open model or feature choices.

| Term | Meaning |
|---|---|
| Eligible sale | A sale in building-class category `01`–`03`, with recorded price of at least `$10,000`, matched to a PLUTO lot with a valid ZIP. |
| Comparison window | The 12 months before the target sale, ending the day before its sale date. |
| Comparison set | Eligible sales in the target property's PLUTO ZIP that fall in its comparison window. |
| Label | `1` when the target sale price is above the comparison-set median; `0` when it is equal to or below the median. Skip the target when the comparison set has fewer than 20 sales. |
| Prediction-time input | The property address and proposed sale date available to the A5 request. |
