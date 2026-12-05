# Credit policy strategy
## Aim
Reduce payment difficulties while avoiding unnecessary rejection of customers who can repay.

## Suggested review process
| Stage | Action | Reason |
|---|---|---|
| Application | Check identity, income evidence and missing fields | Avoid treating unknown values as negative evidence |
| Affordability | Verify existing obligations and monthly repayment capacity | Loan size should reflect ability to repay |
| Credit history | Review low external scores and prior refusal reasons | Prior refusal rate was 10.32% vs 7.07% without refusal among recorded histories |
| Manual review | Offer alternatives when history or income documents are limited | Thin credit files are not proof of high risk |
| Terms | Set amounts, tenure and pricing using validated affordability and risk estimates | No numerical pricing threshold is justified by this EDA |
| Fairness | Do not use gender as an approval or pricing factor; audit demographic outcomes | Observed group differences are not individual risk evidence |
| Monitoring | Track approval rate, payment difficulty rate and missed good borrowers with future outcome data | Validate impact before rollout |

## Implementation notes
Start with a controlled pilot and compare approval and payment difficulty rates with the existing process. Check false rejections through suitable follow-up or validation methods, because repayment is not observed for rejected applicants in this dataset. Review missing-score applicants separately. Offer documented reasons and a review process where appropriate.

## Limitations
The analysis is observational. It is not a validated predictive model, and the dataset does not establish a comparable industry benchmark. The 8% benchmark used in the notebook is illustrative only. Verify applicable lending and fairness requirements before implementation.
