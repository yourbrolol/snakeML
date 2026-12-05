# AGENTS.md

## Project

snakeML is a portable machine learning engine
implemented in Python and it's stdlib.

## Core principles

- Prefer standard-library implementations.
- Avoid unnecessary dependencies.
- Prioritize numerical correctness.
- Keep abstractions modular and extensible.
- Do not introduce unnecessary complexity.
- Preserve existing public APIs unless explicitly requested.

## Development rules

- Understand existing architecture before proposing changes.
- Do not modify files outside the requested scope (if needed, explicitly tell it).
- Do not silently introduce new dependencies.
- Never remove tests to make an implementation pass.
- Explain architectural trade-offs before implementing significant changes.

## Numerical computing

- Consider numerical stability.
- Explicitly handle edge cases.
- Preserve documented shape and indexing semantics.
- Test operations against independently verified
  mathematical results.

## Agent interaction

- Explain proposed changes before implementing them.
- Do not make unrelated refactors.
- Do not fabricate benchmark results.
- Distinguish verified behavior from assumptions.
- The researcher makes final architectural decisions.

## Project structure

- autograd: autograd implementation, backward functions.
- training: model implementations.
- debug: debugging logic.
- dev: developer notes
- docs: project documentation.
- matlib: computational kernels.
- site: mkdocs documentation
- structs: data structures, specifically Array (np.ndarray alternative).
- tests: project tests.
- localdev: local development sandbox.

Main things to keep in mind:
- Array: the main data structure behind most of the computations.
- Value: implements backward functions on top of Array

Redaction date: November 15th, 2026.
