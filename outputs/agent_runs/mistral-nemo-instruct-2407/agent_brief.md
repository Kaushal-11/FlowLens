**Bottleneck Brief**

**Process Overview**
The purchase-to-pay process handles 251,463 cases, with main item categories being '3-way match, invoice after GR' (220,810 cases), '3-way match, invoice before GR' (15,129 cases), and 'Consignment' (14,497 cases). The typical throughput time is 64.04 days (median).

**Top Bottlenecks**
The top 5 transitions that hold the most waiting time are:

1. **Record Invoice Receipt → Clear Invoice** (134,492 cases, median wait: 866.33 hours, 33.7% of total wait)
2. **Record Goods Receipt → Record Invoice Receipt** (111,961 cases, median wait: 307.68 hours, 13.9% of total wait)
3. **Remove Payment Block → Clear Invoice** (49,398 cases, median wait: 612.07 hours, 10.3% of total wait)
4. **Create Purchase Order Item → Vendor creates invoice** (103,126 cases, median wait: 155.7 hours, 7.0% of total wait)
5. **Vendor creates invoice → Record Invoice Receipt** (95,054 cases, median wait: 112.12 hours, 6.8% of total wait)

**Rework Loops**
There are 6 reported rework loops, affecting 45,810 cases (18.22% of total cases). The excess delay share due to rework is 3.07%. The most prevalent rework loop is 'Cancel Invoice Receipt', affecting 6,424 cases and adding 454,386.45 hours of excess delay.

**Manual Effort**
There are 1,035,645 manual touchpoints across 251,463 cases, resulting in 4.12 manual touchpoints per case. Approval touchpoints total 50,988, with 0.2028 approval touchpoints per case. The top manual activities are 'Create Purchase Order Item' (232,240), 'Record Goods Receipt' (227,374), and 'Record Invoice Receipt' (217,515).