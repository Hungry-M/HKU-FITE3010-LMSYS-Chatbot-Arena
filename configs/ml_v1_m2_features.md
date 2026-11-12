# ML v1 M2 feature specification

Use development F0 for screening and F1/F2 for confirmation in the locked ML v1 split. Decode the original fields
with the existing JSON-list decoder. Join turns with newlines for feature
extraction. Use normalized prompt groups only for the split.

## Prompt requirements

Match the following English cues case insensitively after folding whitespace
in the decoded prompt. Match at word boundaries. Each flag is binary and a
prompt can have several flags.

| Flag | Matching phrases |
| --- | --- |
| Brief | "briefly", "concisely", "be brief", "be concise", "keep it short", "keep it brief", a "short", "brief" or "concise" answer/response/summary, or "in one/two/three sentences" (also digits 1–3 and singular "sentence") |
| Steps | "step by step" or "step-by-step", "numbered steps", "ordered steps", or "list/outline/show/explain/describe/give [the] steps" |
| Code | "write/provide/generate/give/show/include" followed by optional words from "me/the/some/a/an/example/sample/python/javascript/sql/java" and then "code/script/program/function" |

These are lexical cues. They can match quoted or negated requests, and miss
paraphrases, implied requirements and other languages. Retain unmatched rows.
Report each flag's count and fraction on F0 fit rows before scoring.

## Response differences and interactions

All differences are A minus B, computed before feature scaling.

| Requirement | First difference | Second difference |
| --- | --- | --- |
| Brief | Existing log character difference, log(1 + chars A) minus log(1 + chars B) | Count nonempty paragraphs separated by one or more blank lines. Whitespace-only lines count as blank. |
| Steps | Existing list item difference from E1. Recognize line-start bullets (-, *, +, •) and numeric markers ending in a period or closing parenthesis. | Count lines that start with "Step" and an Arabic numeral, case insensitively. Allow leading spaces, a Markdown heading prefix, and an opening emphasis marker. |
| Code | Count complete Markdown fence pairs. Fence lines start with at most three spaces or tabs and use at least three backticks or tildes. The closing run matches the opening run exactly. | Divide characters between the opening and closing lines by all decoded response characters. Include line breaks inside the block and exclude the fence lines. Use zero for an empty response. |

Create exactly six products, two per row of the table. Each multiplies its
binary requirement flag by one of the corresponding raw differences.
Standalone code differences use complete fences; the 80 existing pair
features retain their original definitions.

## Subsets

Evaluate these overlapping masks only on development validation rows. Report
the row count, Log Loss and accuracy for each. Empty masks have null scores.

| Subset | Definition |
| --- | --- |
| Brief, steps, code | Each respective prompt flag is set |
| No requirement | All three flags are zero |
| Tie | Ground truth is the tie class, used only for reporting |
| Decisive | Ground truth is A or B, used only for reporting during confirmation |
| Long text | Total decoded characters across Prompt, A and B is at least the 90th percentile of the current development fold's fit rows, using the higher observed order statistic |
| Multiple turns | The raw Prompt parses as a JSON list with at least two nonempty string turns |
| Contains code | At least one complete fenced code block in Prompt, A or B |

## Feature sets

- E3 uses E2 with C=0.1 plus the 80 existing pair features and four new
  differences. The existing log-length and list-count columns already supply
  the other two standalone differences.
- E4 adds the three requirement flags to E3. E5 adds the six products to E4.
  Fit per-column standard deviations on F0 fit rows and scale without
  centering the numeric block. Keep the TF-IDF blocks and SAGA settings fixed.
- E6a adds the three flags to the original E1 features. E6b adds the six
  products to E6a. Use unscaled features and the unchanged E1 estimator.
