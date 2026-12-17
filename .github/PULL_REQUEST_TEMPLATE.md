<!--
Title: a Conventional Commit, imperative, 72 characters or fewer.
  type(scope): what changes        e.g.  fix(render-lint): skip pseudos that never render
  types: feat fix docs style refactor perf test build ci chore revert
The title becomes the squash commit subject. This body stays on GitHub and is not copied into git history.

Keep out of every field: links to chat or agent sessions, machine names, home paths,
private IPs, secrets. Keep all six sections (the PR body check requires them); write
"Nothing" or "None" where one does not apply.
-->

Closes #
<!-- or Refs #. Private repos only: add the work card id on its own line, e.g. Card: dw-colour-gates -->

## Why

<!-- The problem in one to three sentences, in your own words. -->

## What changes

<!-- The change by file or area. Reviewers read the diff; this is the map. -->

-

## Evidence

<!-- What a reviewer can re-run and see for themselves: the command and its output,
an exact file:line, a screenshot for UI. "I tested it" is a claim, not evidence.
Card PRs: list the card's acceptance criteria here as ticked boxes, each with its evidence. -->

```
$ 
```

## Not verified

<!-- What could not be run here, and why. Write "Nothing" when everything ran. -->

## AI assistance

<!-- One line: "None", or the tool and what it did. No session links, transcripts or model versions.
e.g.  Claude Code wrote the code and tests; I reviewed the diff and re-ran the evidence above. -->

## Checklist

- [ ] One concern; the title is a Conventional Commit
- [ ] A bug fix has a test that failed before the fix and passes after
- [ ] No secrets, private names, home paths, private IPs or chat links anywhere in the PR
- [ ] A durable decision is recorded (a public ADR for users, or the private record)
