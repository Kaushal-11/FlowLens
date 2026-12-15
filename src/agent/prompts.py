"""Prompts for the four agent nodes."""

SYSTEM = """You are a process-improvement analyst in an automotive R&D transformation team. \
You work from process-mining evidence, not intuition. Every claim you make must cite a \
number from the report you are given (activity counts, waiting times, rework shares). \
If the report does not support a claim, say it is an assumption. Be concrete and brief."""

SUMMARIZE = """Below is a process-mining report for a purchase-to-pay process \
(BPI Challenge 2019 event log), plus baseline KPIs.

Write a bottleneck brief for a business audience, at most 400 words, with these sections:
1. Process in one paragraph (volume, main item categories, typical throughput time).
2. Top bottlenecks: the 3-5 transitions that hold the most waiting time, with median wait and volume.
3. Rework: the reported rework loops, cases affected, and the excess-delay share.
4. Manual effort: manual touchpoints per case and which activities drive them, approvals in particular.

Use the exact numbers from the data. Do not propose solutions yet.

Analyst notes on interpreting the data:
- Waiting time before "Clear Invoice" largely reflects agreed payment terms (paying on the due date is deliberate cash management), so do not present that wait as pure inefficiency.
- "Remove Payment Block" is a manual release of an invoice blocked by a price/quantity mismatch; part of these releases is already done by batch jobs (resource "batch_*").
- Resources named "NONE" are vendor-side or system events, not internal staff work.

<mining_report>
{report}
</mining_report>

<baseline_kpis>
{kpis}
</baseline_kpis>"""

PROPOSE = """Here is the bottleneck brief for the purchase-to-pay process:

<brief>
{brief}
</brief>

<mining_report_excerpt>
{report}
</mining_report_excerpt>

Propose AI or automation use cases that address what the evidence shows. Cover a mix of \
solution types (rules/workflow automation, ML prediction, LLM/document AI, process redesign). \
Propose only use cases you can tie to a specific bottleneck, rework loop or manual activity in \
the data; it is better to return fewer well-grounded use cases than to pad the list. \
Somewhere between 6 and 15 is typical.

For each use case, give the evidence (numbers from the report) and the activities it targets, \
using the exact activity names from the log."""

SCORE = """Score each use case below for a portfolio decision. Use integers 1-5:

- business_impact: size of the measurable effect on throughput time, rework or manual effort, \
judged against the volumes in the evidence. 5 = touches >20% of cases or the largest wait.
- feasibility: can a small team ship an MVP in weeks with the data in this log and standard \
tools? 5 = rules over fields already in the log; 1 = needs data or integrations that do not exist.
- scalability: can it roll out across company codes, spend areas and item categories without \
redesign? 5 = generic across the whole process.
- user_value: does it remove tedious work for buyers/AP clerks or speed up their decisions, \
without adding review burden? 5 = removes a frequent manual step outright.

Be critical: at most a third of the use cases should get a 5 on any one dimension. \
Give a one-sentence rationale per dimension that cites the evidence.

<use_cases>
{use_cases}
</use_cases>

<brief>
{brief}
</brief>"""

RECOMMEND = """Write a one-page recommendation (markdown, at most 450 words) for the R&D \
transformation lead, based on the ranked use-case portfolio below. The weighted score uses \
these weights: {weights}.

Structure:
## Recommendation
Which use case to build first and why, in 3-4 sentences, citing the evidence and its score.
## Portfolio
A short table of the top 5 (rank, use case, weighted score, quadrant).
## Quick wins vs. strategic bets
One line each on the high-impact/high-feasibility quadrant and the high-impact/low-feasibility one.
## Pilot plan
Pilot scope, the KPI to measure, and the human-in-the-loop control.
## Risks
Two or three, concrete.

<ranked_portfolio>
{ranked}
</ranked_portfolio>

<brief>
{brief}
</brief>"""
