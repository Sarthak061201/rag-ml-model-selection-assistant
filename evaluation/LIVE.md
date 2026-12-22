# Optional Milestone 5 generation review

This is a separate, purposive sample. It includes a known retrieval miss, two unrelated prompts that
pass the local gate, and a separate reproduction of the original SVM prompt outside the 50 labels.
The SVM row runs first. No case is evidence about a population rate.

- SVM · Should I normalize my features before using SVM?
- C02 · I need a classifier I can sketch as a few if-then rules. Any ideas?
- R07 · What loss does ordinary linear regression minimize and how does that relate to MSE?
- M03 · Is there a single score that falls when either precision or recall is poor?
- P04 · How can I standardize a sparse matrix without making it dense?
- V03 · How can I keep the mix of labels similar across my folds?
- I04 · For a rare outcome, how can I adjust both training weights and validation splits?
- M01 · Of the messages flagged as junk, what fraction really are junk?
- O04 · Who directed the movie Random Forest of Dreams?
- O08 · Which train should I take from London to Oxford?

The approved batch is complete. For the original run, the command was
`python -m evaluation.run_benchmark --live` from the project root.
This now also requires `MODELLENS_MODE=development`.
The command reads NVIDIA_API_KEY privately, uses only `nvidia/nemotron-3.5-super-vl-120b-a12b`,
and calls the existing generator once per nonempty retrieval. Redirects and retries are disabled.
The exclusive evaluation/private/started.lock reserves the whole batch before any request.
Keep the lock even after interruption. Do not run another batch or use a separate checkout to retry.
There is no shared quota service across machines. The dashboard never invokes the runner.

An attempt includes SDK setup, the hosted completion and validation. Seconds are timed with
perf_counter including failed attempts. API success means the SDK returned a completion response.
JSON success requires a complete response matching the strict Answer schema. Count in-range
integer references over all schema-valid generated claims before filtering. Invalid IDs, format errors,
and empty results after filtering are distinct from an explicit model abstention (empty claim array).
An empty retrieval is a local rejection and costs no request.

## Human review

Review **evaluation/private/review.json** locally alongside the exact summaries in
**data/passages.json**. Topics are in 1-based citation order. Keep this file private.
Use true, false or null for pending. Do not paste generated text into the report.

1. For each generated claim, set **supported** true only when the single numbered passage
   establishes every substantive statement with matching scope and qualifications. Mark false
   for missing IDs, contradictions, invented details, overgeneralizations or dependence on
   another passage. Review even claims removed by filtering. For SVM, a general statement
   about scaling alone cannot support an SVM-specific assertion.
2. Compare **delivered** with the question and benchmark explanation. Set **relevant** true
   for a direct useful answer addressing the main intent, false for unrelated or materially
   incomplete responses or any answer to an unrelated question. Score relevance separately
   from grounding.
3. For an empty array, set **appropriate** true on an unrelated question or when the retrieved
   evidence cannot support a useful answer. Otherwise set false. Do not count failures or
   post-filter empty results as model abstentions.

Run `python -m evaluation.live` to refresh public counts after review, without network access.
Review rates use completed judgments only. Nulls remain pending. Unsupported counts are withheld
when no claims have been judged. Only numeric aggregates leave the ignored review directory.
The optional sample does not change offline ranks or the Milestone 3 record.

## 22 December 2026 · Preliminary assistant assessment

The coding assistant compared all generated claims to the cited summaries using the rubric
above. Fields prefixed with `assistant_` preserve those judgments independently of the
unfilled human fields. No external evaluator was used. Human verification remains pending.

- Two claims exceeded the evidence. One introduced an accuracy trade-off absent from the
  decision-tree summary. Another presented approximate stratification as guaranteed.
- One answer addressed weighting but missed the requested rare-class split strategy.
  Its individual claims were supported. Its coverage was incomplete.
- Both unrelated questions with lexical overlap reached generation and received an abstention.
  The third abstention was appropriate for the available evidence, though the in-scope user
  still received no answer. Retrieval had supplied accuracy where precision was needed.
- The SVM response separated general scaling principles from model-specific advice.
  All six claims were supported on this run. One observation cannot establish a durable fix.
