# Contributing to SageSched

Thank you for considering contributing to SageSched! This document provides guidelines for contributing.

## Getting Started

1. **Fork** the repository
2. **Clone** your fork locally
3. Create a **feature branch** from `main`
4. Make your changes
5. Run tests to ensure nothing is broken
6. Submit a **Pull Request**

## Development Setup

```bash
# Predictor
cd predictor
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q

# Scheduler
cd scheduler_mvp
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q

# Proxy
cd predictor/proxy
npm install
npx tsc
```

## Code Style

- **Python**: Follow PEP 8. Use type hints where possible.
- **TypeScript**: Strict mode enabled. Prefer `const` over `let`.
- Keep functions focused — one function, one responsibility.
- Write docstrings for public APIs.

## Pull Request Guidelines

- Keep PRs focused on a single change
- Include tests for new features
- Update documentation if you change public APIs
- Write clear commit messages describing the "why"

## Reporting Issues

When filing an issue, include:

- Steps to reproduce
- Expected vs. actual behavior
- Python/Node version, OS
- Relevant logs or error messages

## Project Areas

| Area | Directory | What to contribute |
|---|---|---|
| Prediction accuracy | `predictor/app/services/` | Better ML models, retrieval strategies |
| Scheduling policies | `scheduler_mvp/app/scheduler/` | New scheduling algorithms, budget strategies |
| Load balancing | `predictor/proxy/src/` | Provider support, congestion algorithms |
| Benchmarks | `scheduler_mvp/scripts/` | New benchmark scenarios, real trace replay |
| Documentation | `README.md`, `docs/` | Tutorials, examples, translations |

## License

By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
