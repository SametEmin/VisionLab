# Contributing via MCP / second clone

This repository (`VisionLab-fork`) is used as a **working fork** of
[SametEmin/VisionLab](https://github.com/SametEmin/VisionLab) because GitHub does
not allow the same user to fork their own parent repository.

## Workflow

1. Clone **VisionLab-fork** and branch from `main`.
2. Make changes (prefer small, focused PRs).
3. Push the branch to **origin** (`SametEmin/VisionLab-fork`).
4. Open a pull request **into** `SametEmin/VisionLab` (`upstream`):

```bash
gh pr create --repo SametEmin/VisionLab \
  --head SametEmin:VisionLab-fork:YOUR_BRANCH \
  --base main \
  --title "Your title" \
  --body "What changed and how to test"
```

Or use the GitHub UI: compare across forks  
`SametEmin/VisionLab-fork` → `SametEmin/VisionLab`.

## Remotes

| Remote | URL |
| --- | --- |
| `origin` | https://github.com/SametEmin/VisionLab-fork.git (push here) |
| `upstream` | https://github.com/SametEmin/VisionLab.git (PR target) |

Sync with upstream:

```bash
git fetch upstream
git checkout main
git merge upstream/main
git push origin main
```
