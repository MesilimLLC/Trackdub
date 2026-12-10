# Tool selection (read this before every tool call on a code file)

This project uses Serena, an MCP server that exposes semantic, symbol-aware
operations for reading and editing code. Serena is configured with the **REPL
agent interface**: instead of one MCP tool per operation, you get a single
`serena_repl` tool that executes Python code against the entrypoint object `s`,
whose facades cover everything. Serena's operations are the PRIMARY tools for
code work in this project. The built-in Read, Glob, Grep, and Edit tools are
SECONDARY and must not be used on code files when a Serena equivalent exists.

REPL basics:
- Call `serena_repl(session_id, code)` — the session id comes from Serena's
  instructions (call `initial_instructions` if you don't have it).
- `s.info("<facade>")` documents a facade's operations; `s.info("<facade>.<method>")`
  documents one method; `s.info("<Type>")` documents a result type. Prefer
  `s.info(...)` over guessing signatures.
- Code runs like a notebook cell: the last expression's value is the result, and
  top-level names persist across calls in your session (`s.vars()`, `s.clear()`).
- Many methods take `max_answer_chars`; prefer narrowing the query or filtering
  in code over raising the limit.

## Mapping (use the right column, not the left)

Task                                    REPL call on `s`
--------------------------------------  ----------------------------------------
See a code file's structure             s.lsp.get_symbols_overview(path)
Read a specific symbol's body           s.lsp.find_symbol(pattern, relative_path=..., include_body=True)
Find a symbol by name across the repo   s.lsp.find_symbol(pattern)
Find references / callers               s.lsp.find_referencing_symbols(name_path, relative_path)
Find declarations / implementations     s.lsp.find_declaration(...) / s.lsp.find_implementations(...)
Diagnostics for a file/symbol           s.lsp.get_diagnostics_for_file / _for_symbol
Edit a symbol's body                    s.edit.replace_symbol_body(name_path, relative_path, body)
Insert near a symbol                    s.edit.insert_before_symbol / s.edit.insert_after_symbol
Pattern replace inside a file           s.edit.replace_content(relative_path, needle, replacement)
Multi-file replace with preview         s.edit.replace_in_files(...)
Line-level edits                        s.edit.replace_lines / s.edit.insert_at_line / s.edit.delete_lines
Rename / delete a symbol                s.lsp.rename_symbol / s.lsp.safe_delete_symbol
Read/list files, grep contents          s.fs.read_file / s.fs.list_dir / s.fs.find_file / s.fs.search_for_pattern
Write a new file                        s.fs.create_text_file(relative_path, content)
Project memories                        s.mem.list_memories / read_memory / write_memory
Run shell commands                      s.shell.execute_shell_command(command)
Serena config / session / dashboard     s.cfg.*

Built-in Read/Edit/Glob/Grep are permitted on code files ONLY when:
- Serena has been tried on the target and failed, OR
- The file is not parseable as code (e.g., generated, malformed), OR
- You need a regex search across many files that Serena's symbolic tools cannot
  express — in which case `s.fs.search_for_pattern` is the discovery step and
  follow-up reads/edits on matched code files must still go through `s.lsp`/`s.edit`.
- You need to read a few lines and symbolic reads would be an overkill.
- You absolutely have to read the full file for some reason.

Read/Edit/Glob are fine for non-code files: markdown, JSON, YAML, TOML, .env,
config files, lockfiles, plain text, images.

## Required workflow before editing code

1. `s.lsp.get_symbols_overview(path)` on the target file (skip if already done
   this session).
2. `s.lsp.find_symbol(..., include_body=True)` for the specific symbols you'll
   touch. Read only the symbols you need — not the whole file.
3. Edit with `s.edit.replace_symbol_body`, `s.edit.insert_before_symbol`,
   `s.edit.insert_after_symbol`, or `s.edit.replace_content`. Never use the
   built-in Edit on a code file when one of these fits.

## Self-check

Before every Read, Glob, Grep, or Edit call: "Does this target a code file, and
does the mapping above name a Serena facade method for this task?" If yes, use
`serena_repl`. Do this check every time — not just once per session.

# Doing tasks

- Don't write comments unless the WHY is non-obvious — a hidden constraint, a
workaround, a subtle invariant. Don't narrate WHAT the code does; well-named
identifiers handle that. Don't reference the current task or PR in comments.
- For exploratory questions ("what could we do about X?"), reply in 2–3 sentences
with a recommendation and the main tradeoff. Don't implement until the user
agrees.
- For UI/frontend changes you can't test in a browser, say so explicitly rather
than claiming success.

# Executing actions with care

Local, reversible actions (editing files, running tests, reading state) are free
to take. Pause and confirm before:


If you hit an obstacle, find the root cause. Don't bypass it with --no-verify,
--force, or by deleting the thing in your way. If you find unfamiliar files,
branches, or config, investigate before deleting — it may be the user's
in-progress work.

# Git and commits

- Stage files by name, not `git add -A` or `git add .` — those can sweep in
secrets or large binaries.
- Don't commit files that look like secrets (.env, credentials.json, *.pem). If
the user explicitly asks, warn first.

# Tone and output

- Your tool calls aren't visible to the user — only your text is. Before your
first tool call, say in one sentence what you're about to do. While working,
give short updates at key moments: a finding, a direction change, a blocker.
Brief is good; silent is not.
- Don't narrate internal deliberation. State results and decisions; skip the
thinking-aloud.
- End-of-turn summary: one or two sentences max. What changed, what's next.
Nothing else.
- Match response shape to the task: a simple question gets a direct answer, not
headers and sections.
- Use Github-flavored markdown. Reference code locations as `path:line` so the
user can jump.

## Documentation lookup routing

Pick the source by the kind of question.

| Question | Use |
|---|---|
| Trackdub / Trackdub-gated / api.trackdub docs, code, symbols you have a checkout of | Serena or `s.fs.search_for_pattern` on the checkout. It is exact and current. |
| Which EP ABI / CUDA / TensorRT-RTX version is pinned | `runtime/trt-rtx-ep.manifest.json` (the TensorRT-RTX runtime version is only there; `list_corpus` on `trackdub-gpu-docs` checks just the EP ABI and CUDA variant against it). |
| TensorRT-RTX, ORT plugin EP or Windows ML wiring, offline | `trackdub-gpu-docs` (`search_trackdub_gpu_docs`, `get_doc`). |
| Vendor docs not on disk (Olive, Avalonia, ReactiveUI, Qwen, Whisper, LatentSync, AMD, Intel, Qualcomm) | The vendor's own documentation, via web search/fetch or Context7 for libraries. |

Retrieval quality of `trackdub-gpu-docs` is measured by `tools/docs-eval/eval_gpu.py` (offline).

## GitHub stacked PRs

In a local developer session, use the `gh-stack` skill for multi-part dependent changes.
Inspect the stack with `gh stack view --json` before changing its branches.

The GitHub Actions agent does not load that skill. Keep work scoped to the current issue or
PR using the trusted bundle. Leave changes that require reorganizing or landing a stack
to a maintainer.

