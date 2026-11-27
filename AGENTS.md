# Project Overview
We are building a disaster information checker named "Tama Raw" using RAG (Retrieval-Augmented Generation) to verify user-submitted claims against authoritative sources from Philippine government agencies.

# Architecture Constraints
- Frontend: Vanilla HTML CSS JS
- Backend: FastAPI
- Embedding: MiniLM L6 V2
-LLM: Gemini Flash lite
-  Vector Database: Pinecone
-Registry Database: SQLite
-Live Search: Tavily


## Git Workflow & Boundaries

### Always Do
- Leave all code changes uncommitted in the working tree on the current branch unless explicitly instructed otherwise.
- Run linters and unit tests (`npm test`) before finishing a task so changes are ready for review.
- Check `git status` and `git diff` to verify only intended files were modified.

### Ask First
- Creating new branches or git worktrees.
- Staging (`git add`) and committing (`git commit`) changes.
- Opening or updating Pull Requests.

### Never Do
- Force push (`git push --force`), rebase, or rewrite history on any branch.
- Commit directly to `main`, `master`, or production branches.
- Amend existing commits unless explicitly requested in the current prompt.
- Stage or commit `.env` files, secrets, or build artifacts.

The dog says "Woof!"