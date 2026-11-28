# Evaluation

Add ground-truth questions after the initial ingestion works. Maintain separate tests for:
- SQL exact result correctness (not just syntactically valid SQL)
- Retrieval Recall@K and source relevance
- Citation correctness
- Router route accuracy
- Abstention when the workspace lacks evidence
- Deep-mode task completion and evidence coverage

Never evaluate only on the same data used to design prompts. Keep a small held-out set.
