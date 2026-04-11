# Micro Grid

> Optimization and robustness improvement of electrical networks.

## Stack
- **Python** : [Python part role]
- **Julia** : [Julia part role]

## Contributing

This project follows the **Git Flow** workflow:

| Branch | Role |
|---|---|
| `main` | Stable, production-ready code |
| `develop` | Continuous integration |
| `feature/xxx` | Feature development |
| `hotfix/xxx` | Urgent fix on main |

### Opening a PR
1. Create a branch from `develop` : `git checkout -b feature/my-feature`
2. Code, commit
3. Open a PR towards `develop`
4. **Wait for at least 1 approval** before merging

## Setup

### Python
```bash
cd python
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Julia
```bash
cd julia
julia --project=. -e "using Pkg; Pkg.instantiate()"
```