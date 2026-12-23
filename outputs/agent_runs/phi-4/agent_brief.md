### Bottleneck Brief: Purchase-to-Pay Process Analysis

#### 1. Process Overview
The purchase-to-pay process analyzed spans from January 1, 2018, to January 18, 2019, with a total of 251,463 cases and 1,587,802 events. The process involves various item categories, with the most common being "3-way match, invoice before GR" (220,810 cases, median throughput time of 66.35 days), followed by "3-way match, invoice after GR" (15,129 cases, median throughput time of 63.23 days). The overall median throughput time is 64.04 days, with a mean of 69.5 days.

#### 2. Top Bottlenecks
The primary bottlenecks in the process are transitions with significant waiting times:

- **"Record Invoice Receipt" to "Clear Invoice"**: This transition has the highest waiting time, with a median wait of 866.33 hours and 134,492 cases affected, accounting for 33.7% of total wait time.
- **"Record Goods Receipt" to "Record Invoice Receipt"**: Affects 111,961 cases with a median wait of 307.68 hours, contributing 13.9% to total wait time.
- **"Remove Payment Block" to "Clear Invoice"**: Involves 49,398 cases with a median wait of 612.07 hours, holding 10.3% of total wait time.
- **"Create Purchase Order Item" to "Vendor creates invoice"**: Affects 103,126 cases with a median wait of 155.7 hours, contributing 7.0% to total wait time.
- **"Vendor creates invoice" to "Record Invoice Receipt"**: Involves 95,054 cases with a median wait of 112.12 hours, accounting for 6.8% of total wait time.

#### 3. Rework
The process includes six reported rework loops, affecting 45,810 cases (18.2% of total cases). The rework loops contribute to 30.75% of excess delay in throughput. Key rework loops include:

- **"Cancel Invoice Receipt"**: Affects 6,424 cases with a median delay increase of 968.17 days.
- **"Change Quantity"**: Involves 17,579 cases, increasing median delay by 27.35 days.
- **"Change Price"**: Affects 11,189 cases, increasing median delay by 21.85 days.

#### 4. Manual Effort
The process involves significant manual effort, with an average of 4.118 manual touchpoints per case. Key activities driving manual effort include:

- **"Create Purchase Order Item"**: 232,240 touchpoints.
- **"Record Goods Receipt"**: 227,374 touchpoints.
- **"Record Invoice Receipt"**: 217,515 touchpoints.

Approval touchpoints are particularly notable, with 50,988 total approval touchpoints, averaging 0.2028 per case. The activities with the most approval touchpoints are:

- **"Change Approval for Purchase Order"**: 7,474 touchpoints.
- **"Clear Invoice"**: 18,566 touchpoints.

This analysis highlights critical areas for potential process improvement, focusing on reducing waiting times and manual efforts.