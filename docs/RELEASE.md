# Releasing

How a new version of this research scaffold is cut. The process is
deliberately manual: there is no CI/release workflow in this
repository, so the checks below are run locally by the maintainer.
Nothing here publishes to PyPI — a release is a git tag plus a GitHub
Release, unless the maintainer explicitly decides otherwise.

## The automated gate

```bash
python3 scripts/check_release.py
```

Stdlib-only, offline and read-only. It fails (exit 1) unless **all**
of these hold:

1. **One version everywhere.** `pyproject.toml` (`[project] version`),
   `src/agi_core/__init__.py` (`__version__`), `CITATION.cff`
   (`version:`) and the newest `CHANGELOG.md` heading agree. The
   changelog heading may still read `## Unreleased (x.y.z)` while the
   release is being prepared.
2. **No committed secrets.** Every text file is scanned for known
   credential shapes (OpenAI/Anthropic, GitHub, AWS, Slack and Google
   keys, private-key blocks, long `Bearer` tokens), hard-coded
   `api_key`/`password`/`secret`-style assignments with a long quoted
   literal, and stray `.env` files (`.env.example` is allowed).
   Findings print only `path:line` and the pattern name, never the
   value. This is a tripwire, not a guarantee — keep GitHub secret
   scanning / push protection enabled as the second line of defence.
3. **README links resolve.** Every local link target in `README.md`
   exists inside the repository. External URLs and `#anchors` are
   not fetched (the check is offline), so eyeball those by hand.

`tests/test_release_check.py` covers the checker itself, including
that the real tree passes, so `python -m pytest` re-runs the gate.

## Checklist

### 1. Prepare

- [ ] Decide the version (semver; pre-1.0, breaking changes bump the
      minor). Update it in **all four** places listed above.
- [ ] Finalise `CHANGELOG.md`: turn `## Unreleased (x.y.z)` into
      `## x.y.z` (a date suffix, `## x.y.z - YYYY-MM-DD`, also
      parses), keep entries newest-first, and describe user-visible
      changes honestly — no capability or benchmark claim without the
      evidence to back it.
- [ ] Add `date-released: YYYY-MM-DD` to `CITATION.cff` if you want
      citations to carry the release date.
- [ ] Regenerate generated docs and confirm they are fresh:
      `python3 scripts/generate_module_catalogue.py --check`
- [ ] Skim `README.md` for stale claims (module list, quick-start
      commands, version mentions) and check its external links open.

### 2. Verify

```bash
python3 scripts/check_release.py     # version / secrets / README links
python -m pytest                     # full suite, incl. the gate above
python benchmarks/run_benchmarks.py  # only if results are quoted
```

- [ ] All three pass on a clean tree (`git status` shows only the
      intended release edits).
- [ ] Smoke-test the install the way a newcomer would, in a throwaway
      environment, without any API key set:

      ```bash
      python3 -m venv /tmp/agi-release-check
      /tmp/agi-release-check/bin/pip install .
      /tmp/agi-release-check/bin/agi-core demo
      /tmp/agi-release-check/bin/agi-core eval
      ```

- [ ] If the secret scan ever fires on a real credential: stop, do
      not commit or tag, rotate/revoke the credential first, then
      remove it from the tree (and from history if it was committed)
      before re-running the gate. Deleting the line alone is not
      enough once a secret has been pushed.

### 3. Tag and publish

```bash
git add -A
git commit -m "Release x.y.z"
git tag -a vx.y.z -m "AGI Cognitive Architecture x.y.z"
git push origin main vx.y.z
```

- [ ] Create the GitHub Release from the `vx.y.z` tag, pasting the
      matching `CHANGELOG.md` section as the notes.
- [ ] After publishing, open the release page and the README on
      GitHub once to confirm links and rendering survived.

### 4. After

- [ ] Open the next `## Unreleased` section at the top of
      `CHANGELOG.md` when the next change lands (add the target
      version in parentheses, e.g. `## Unreleased (0.6.0)`, once the
      version sources are bumped to match — the gate requires the
      four sources to agree at all times, not just at release).
- [ ] If a released version turns out to be broken or to contain a
      secret, say so in the GitHub Release notes, mark it as a
      pre-release or delete the release, and ship a fixed patch
      version. Never move or re-use a published tag.
