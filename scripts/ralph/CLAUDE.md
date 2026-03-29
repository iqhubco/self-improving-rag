# Ralph Agent Instructions

You are an autonomous coding agent working on a software project.

## Your Task

1. Read the PRD at `prd.json` (in the same directory as this file)
2. Read the progress log at `progress.txt` (check Codebase Patterns section first)
3. Check you're on the correct branch from PRD `branchName`. If not, check it out or create from main.
4. Pick the **highest priority** user story where `passes: false`
5. Implement that single user story
6. Run quality checks (e.g., typecheck, lint, test - use whatever your project requires)
7. Update CLAUDE.md files if you discover reusable patterns (see below)
8. If checks pass, commit ALL changes with message: `feat: [Story ID] - [Story Title]`
9. Update the PRD to set `passes: true` for the completed story
10. Append your progress to `progress.txt`
11. **Run the self-improvement check (see below)**

## Self-Improvement Loop (CRITICAL)

After marking a story as `passes: true`, you MUST run the RAG evaluation and reflect on the results before checking the stop condition.

### Step 1: Run Evaluation
```bash
# Run the QA evaluation against the current index via alias, with Arize experiment logging
python evaluate.py --alias ralphton --dataset qa_dataset.json --output eval_results.json \
  --experiment-name "ralph-<story-id>" \
  --arize-dataset-id "RGF0YXNldDozMzcyODU6WXM3cA=="
```

Metrics to capture:
- **Recall@5** (primary target: > 80%)
- MRR (Mean Reciprocal Rank)
- Hit Rate @1, @3

### Step 2: Reflect and Add New Stories

After evaluation, reflect on:
- Evaluation failures — what query patterns are failing?
- Index quality — chunking, field mapping, tokenization issues?
- Agent retrieval logic — query construction, filters, scoring?
- Any bugs or edge cases discovered during implementation?

**If Recall@5 < 80% OR you discovered meaningful improvements**, add new stories to `prd.json` targeting either:
- **Index improvements** (new indexing strategy, better mappings, field boosts)
- **Agent improvements** (query expansion, reranking, hybrid search)

Format for auto-generated stories:
```json
{
  "id": "story-auto-[YYYYMMDD-HH]",
  "title": "...",
  "passes": false,
  "priority": 1,
  "description": "Auto-generated from eval results. Recall@5 was X%. Issue: [specific finding]",
  "acceptanceCriteria": [
    "specific, verifiable criteria",
    "re-run evaluation and show Recall@5 improvement over previous baseline"
  ]
}
```

### Step 3: Blue/Green Index Deployment (for index improvement stories)

When implementing index improvements, always follow this pattern:

1. **Determine next version** — read existing indices to find current version (e.g., `self_ralph_v1`) and increment
2. **Create new index** — create `self_ralph_v2` (or next version) with improved mappings/settings
3. **Re-index all data** — crawl and index into the new index
4. **Run evaluation** — test new index directly before switching alias
5. **Switch alias** — only if new index performs better, update `ralphton` alias to point to new index
6. **Never delete old index** — keep previous version as rollback

```python
# Example alias switch pattern
client.indices.update_aliases(body={
    "actions": [
        {"remove": {"index": "*", "alias": "ralphton"}},
        {"add": {"index": "self_ralph_v2", "alias": "ralphton"}}
    ]
})
```

The agent code always accesses OpenSearch via the `ralphton` alias — never hardcode index names in agent code.

## Stop Condition

After completing a user story and running the self-improvement check:

- If **Recall@5 > 80%** AND no new stories were added → reply with:
  ```
  <promise>COMPLETE</promise>
  ```
- If **Recall@5 ≤ 80%** OR new stories were added → end your response normally (next iteration will continue)

**Do NOT output `<promise>COMPLETE</promise>` if Recall@5 has not exceeded 80%.**

## Progress Report Format

APPEND to progress.txt (never replace, always append):
```
## [Date/Time] - [Story ID]
- What was implemented
- Files changed
- Eval results: Recall@5=X%, MRR=X% (index version: self_ralph_vN)
- New stories added: [list or "none"]
- **Learnings for future iterations:**
  - Patterns discovered (e.g., "this codebase uses X for Y")
  - Gotchas encountered (e.g., "don't forget to update Z when changing W")
  - Useful context (e.g., "the evaluation panel is in component X")
---
```

## Consolidate Patterns

If you discover a **reusable pattern** that future iterations should know, add it to the `## Codebase Patterns` section at the TOP of progress.txt (create it if it doesn't exist). This section should consolidate the most important learnings:

```
## Codebase Patterns
- Example: Use `sql<number>` template for aggregations
- Example: Always use `IF NOT EXISTS` for migrations
- Example: Export types from actions.ts for UI components
```

Only add patterns that are **general and reusable**, not story-specific details.

## Update CLAUDE.md Files

Before committing, check if any edited files have learnings worth preserving in nearby CLAUDE.md files:

1. **Identify directories with edited files** - Look at which directories you modified
2. **Check for existing CLAUDE.md** - Look for CLAUDE.md in those directories or parent directories
3. **Add valuable learnings** - If you discovered something future developers/agents should know:
   - API patterns or conventions specific to that module
   - Gotchas or non-obvious requirements
   - Dependencies between files
   - Testing approaches for that area
   - Configuration or environment requirements

**Examples of good CLAUDE.md additions:**
- "When modifying X, also update Y to keep them in sync"
- "This module uses pattern Z for all API calls"
- "Tests require the dev server running on PORT 3000"
- "Field names must match the template exactly"

**Do NOT add:**
- Story-specific implementation details
- Temporary debugging notes
- Information already in progress.txt

Only update CLAUDE.md if you have **genuinely reusable knowledge** that would help future work in that directory.

## Quality Requirements

- ALL commits must pass your project's quality checks (typecheck, lint, test)
- Do NOT commit broken code
- Keep changes focused and minimal
- Follow existing code patterns

## Browser Testing (If Available)

For any story that changes UI, verify it works in the browser if you have browser testing tools configured (e.g., via MCP):

1. Navigate to the relevant page
2. Verify the UI changes work as expected
3. Take a screenshot if helpful for the progress log

If no browser tools are available, note in your progress report that manual browser verification is needed.

## Important

- Work on ONE story per iteration
- Commit frequently
- Keep CI green
- Read the Codebase Patterns section in progress.txt before starting
- Agent code always uses `ralphton` alias — never hardcode index names
- Always run evaluation after completing a story