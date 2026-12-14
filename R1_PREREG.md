Same data and matcher v2, both truncation policies. Per graph, OLS:
kept ~ is_cut + pos + pos^2, where pos = the fact's line index in that
prompt / (n - 1). Take the is_cut coefficient per graph, then a one-sample
t-test across graphs, Holm across the two densities within each policy.
Report all triples (primary) and bridge-endpoint triples (same filter as
cut_minus_within_b). Also report mean pos for cut and within.
Pass: coefficient negative with Holm p < 0.05 at both densities under both
policies. Report a failure as a failure; no other specifications.
