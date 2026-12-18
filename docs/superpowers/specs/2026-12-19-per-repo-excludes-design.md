# Per-repository exclude patterns

Status: draft for approval. Item 1 of 3 (then: recording and presenting
indexing errors; strict mode with healing).

## Intent

A large repository such as `netlife-pl/norel-prestashop` needs to drop its
own noise from indexing and review without changing what other repositories
index or review. Today the only exclude list is global
(`filter.exclude_patterns` in the dashboard Settings, stored in
`settings.global_review_overrides`), so a repo-specific path like
`modules/inpostshipping/vendor/nesbot/carbon/src/Carbon/Carbon.php` has to go
into a list that every repository shares.

Checked-in vendor code stays indexed by default. It has no manifest next to
it in this repo, so dependency review cannot account for it. Excluding it is
a per-repo decision for an admin, not a default.

## Goals

- An admin can set extra glob patterns for one repository on its dashboard
  page.
- The effective exclude list for a repository is the global list plus its own
  list. Every place that uses the global list today uses the effective list:
  full and update index runs, push-triggered indexing, the webhook's
  indexable-file counter, and the review file filter.
- Files that become excluded are removed from that repository's index on the
  next full or update run, together with directory rows that no longer have
  any indexed files. Removing a pattern brings the files back on the next run.

## Non-goals

- A `.mira.yaml` file inside the repository (approach B), or combining it with
  the dashboard setting (approach C).
- Excluding vendor code by default.
- Negation: a repository cannot un-exclude a global pattern.
- Error recording and healing; those are items 2 and 3.

## Anti-goals

- A repository's patterns affecting any other repository.
- Excluded files lingering in the index, so the directory step keeps
  summarizing them.
- A pull request being able to change which of its own files get reviewed.

## Approaches

- **A. Per-repo setting in the dashboard (chosen).** Stored on the repo's row
  like the auto-review branch policy, admin-only, takes effect on the next
  run with no commit. Chosen because it follows an existing pattern
  (`repos.base_branch_policy`) and nothing from the repository is trusted.
- **B. `.mira.yaml` in the repository, read from the default branch.**
  Versioned and reviewed like code, but the server would have to fetch and
  trust a repository file; if ever read from a PR branch, a PR author could
  exclude their own change. The server has no per-repo config loading today:
  `load_config` only finds `.mira.yaml` by walking up from the process's
  working directory (CLI use).
- **C. Both, dashboard on top.** Most flexible, most work and most to explain.

## Design

**Storage.** New column `repos.exclude_patterns TEXT NOT NULL DEFAULT ''`
holding a JSON list of strings, `''` meaning none. Added to both the SQLite
and Postgres schemas with the same `ALTER TABLE ... ADD COLUMN` migration the
branch policy uses (`src/mira/dashboard/db.py:637-639`, `:729`), exposed on
`RepoRecord`, with a `set_repo_exclude_patterns` setter that never creates a
row (same rule as `set_repo_base_branch_policy`).

**API.** `GET` and `PUT /api/repos/{owner}/{repo}/exclude-patterns`, with the
same access rules and 404 behaviour as `/branch-policy`
(`src/mira/dashboard/routers/repos.py:587-632`). `PUT` takes
`{"patterns": [...]}`: trims each entry, drops empty ones and duplicates,
rejects entries over 500 characters or lists over 200 entries (limits are my
call). The repo detail response includes the list.

**Matching.** Same semantics as the global list: `fnmatch` against the full
path or the file name, where `*` also matches `/`. So `*/vendor/*` matches
`public/modules/x/vendor/a.php`, and `public/vendor/*` matches everything
under `public/vendor/`. One shared helper returns the effective list for
`(platform, owner, repo)`; the indexer (`index_repo`, `index_diff`), the
webhook counters (`platforms/github/webhook.py:1011`,
`platforms/forgejo/webhook.py:70` and any equivalents) and the review engine's
`filter_files` call sites (`core/engine.py:860`, `:1625`, `:1681`) use it.
A failure to read the repo setting falls back to the global list and logs a
warning, so a DB problem never blocks a review (matches `load_config`).

**Cleanup.** In `_index_repo`, deleted files are currently
`existing_paths - set(tree_paths)` (`src/mira/index/indexer.py:560-562`),
which keeps files that are in the tree but now excluded. Change it to compare
against the indexable set, so newly excluded files are removed. This also
cleans up files matched by a newly added global pattern. After file removal,
delete directory rows that no longer contain any indexed file
(`remove_paths` in `src/mira/index/pg_store.py:956` and the SQLite store do
not touch `directories` today). Push-triggered runs skip excluded changed
paths and remove them if they were indexed; full cleanup happens on the next
full or update run.

**Manifests are not affected** (my call). `_index_manifests` keeps using the
full tree, so excluding a vendor directory does not hide its `composer.lock`
or `package.json` from the vulnerability scan.

**Dashboard UI.** A section on the repo detail page
(`ui/mira/src/pages/repo-detail.tsx`, next to the branch policy): a textarea
with one pattern per line, a Save button, the global patterns shown read-only
for context, and the note "Takes effect on the next index run. Already
indexed files that match are removed then." Saving does not start a run (my
call); the admin clicks Update Index.

## Testing

- DB: column migration on an existing SQLite and Postgres schema; round trip;
  setter does not create rows.
- API: validation (trim, dedupe, limits), 404 for unknown repo, access rules
  as for branch policy.
- Matching: effective list = global + repo; repo patterns do not leak to
  another repo; fallback to global on DB error.
- Indexer: newly excluded files and their now-empty directories are removed
  on an update run; removing the pattern brings them back; manifests under an
  excluded path are still parsed.
- Review: an excluded path is filtered out of a review for that repo only.

## Left to the builder

Helper placement and caching, exact UI layout and copy, and whether the
repo-detail and repos-list responses both carry the list.
