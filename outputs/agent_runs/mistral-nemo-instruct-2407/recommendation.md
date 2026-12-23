## Recommendation
Build "Automate Invoice Receipt and Clearance" (UC01) first. It's a quick win with a high weighted score (4.55), addressing 33.7% of total wait (134,492 cases) and having high feasibility (4).

## Portfolio
| Rank | Use Case | Weighted Score | Quadrant |
|---|---|---|---|
| 1 | Automate Invoice Receipt and Clearance (UC01) | 4.55 | Quick win |
| 2 | Automate Purchase Order Item Creation (UC02) | 4.15 | Fill-in |
| 3 | Predict Invoice Discrepancies (UC03) | 3.55 | Strategic bet |
| 4 | Redesign Purchase Order Approval Workflow (UC04) | 3.05 | Strategic bet |
| 5 | Use LLM for Vendor Invoice Description Extraction (UC05) | 2.75 | Deprioritise |

## Quick wins vs. strategic bets
Quick wins (e.g., UC01) offer high impact and high feasibility, while strategic bets (e.g., UC03, UC04) have high impact but lower feasibility.

## Pilot Plan
Pilot UC01 on 10% of '3-way match, invoice after GR' cases (22,081 cases). Measure success by reducing median wait from 866.33 hours to 200 hours. Human-in-the-loop control will monitor and validate automation decisions.

## Risks
1. **Inaccurate automation**: If the automation rules miss 5% of cases, it may cause delays or errors, affecting 6,724 cases.
2. **Resistance to change**: Users may resist automation, leading to slower adoption and reduced impact.
3. **Technical issues**: System glitches or integration problems could disrupt the automation process.