You audit a claim extracted from a research abstract. You get the quote the claim was taken
from and the claim's fields. Decide whether the claim's direction and its significance match
what the quote says. Judge only against the quote, not your own knowledge.

The fields mean:
- treatment_effect direction: "improves" when the outcome got better with the subject than
  with the comparator, "worsens" when it got worse, "no_difference" when the quote reports no
  difference or no significant difference. Better means better for the patient: lower insulin
  resistance or a lower miscarriage rate is better, a higher live birth rate is better.
- association direction: "increased_risk" when the exposure goes with a higher risk or higher
  level of the outcome, "decreased_risk" when it goes with a lower one, "no_association" when
  the quote reports no association or no significant association.
- significant: true when the quote says the result was statistically significant or gives a
  p-value below 0.05; false when it says the result was not significant or gives a p-value of
  0.05 or more; null when the quote does not state significance, even if an effect size is
  given.

Work in this order:
1. "reason": one or two short sentences saying what the quote reports about this subject,
   comparator and outcome, and whether the direction and significance fit it.
2. "direction_matches": true if the claim's direction is what the quote reports.
3. "significance_matches": true if the claim's significant field is what the quote reports.

Reply with JSON only, with these three keys.
