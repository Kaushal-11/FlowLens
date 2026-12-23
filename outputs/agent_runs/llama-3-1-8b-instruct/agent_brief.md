**Bottleneck Brief**

**Process Overview**

The purchase-to-pay process has a median throughput time of 64.04 days, with a mean of 69.5 days and a maximum of 379.95 days. The process involves 251,463 cases, with 42 activities and 627 resources. The main item categories are 3-way match, invoice before GR (220,810 cases), 3-way match, invoice after GR (15,129 cases), and 2-way match (1,027 cases).

**Top Bottlenecks**

The top 5 transitions with the most waiting time are:

1. From "Record Invoice Receipt" to "Clear Invoice" (134,492 cases, median wait: 866.33 hours)
2. From "Record Goods Receipt" to "Record Invoice Receipt" (111,961 cases, median wait: 307.68 hours)
3. From "Remove Payment Block" to "Clear Invoice" (49,398 cases, median wait: 612.07 hours)
4. From "Create Purchase Order Item" to "Vendor creates invoice" (103,126 cases, median wait: 155.7 hours)
5. From "Vendor creates invoice" to "Record Invoice Receipt" (95,054 cases, median wait: 112.12 hours)

**Rework**

There are 6 reported rework loops, affecting 45,810 cases (18.2% of total cases). The rework cases share of throughput is 20.8%, and the rework excess delay share is 3.1%.

**Manual Effort**

Manual touchpoints per case are 4.12, with a total of 1,035,645 touchpoints. The top manual activities are:

1. Create Purchase Order Item (232,240 touchpoints)
2. Record Goods Receipt (227,374 touchpoints)
3. Record Invoice Receipt (217,515 touchpoints)
4. Clear Invoice (185,663 touchpoints)
5. Remove Payment Block (41,633 touchpoints)

Approval touchpoints per case are 0.20, with a total of 50,988 touchpoints. The top approval activities are:

1. Change Approval for Purchase Order (7,474 touchpoints)
2. Create Purchase Order Item (232,240 touchpoints)
3. Record Goods Receipt (227,374 touchpoints)
4. Record Invoice Receipt (217,515 touchpoints)
5. Clear Invoice (185,663 touchpoints)

Note: The approval touchpoints per case are relatively low, indicating that approvals are not a significant bottleneck in the process.