Data: frozen graphs, bundle (10).zip, matcher v2, all triples,
each community occurrence scored separately, keep and drop-community.
m = number of input facts in that community mentioning an entity.
Per graph: group occurrences by exact min(m_head, m_tail). In each group
with both cut and within facts, compute cut minus within retention.
Average the groups, weighted by the number of cut facts.
Across graphs: mean, 95% CI and one-sample t-test per density.
Repeat using m_head + m_tail.
Report the raw gap, the matched gap, and the share of cut facts that had
a within match. Do not try other matching rules.
