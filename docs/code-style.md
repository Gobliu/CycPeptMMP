# Code Style

## 1. No Default Arguments

Required inputs must be explicitly provided — never hide them behind defaults. A reader (or a log) should be able to tell exactly what was used without reading the source code.

**Exceptions:** Must be approved by the project owner and logged in `docs/error-handling-exceptions.md` with the file, line, and rationale.

## 2. Fast-Fail Error Handling

Raise an error and stop. Never swallow errors or silently skip. This covers all forms of error suppression:

- Silent `try/except`
- Bare `except`
- `warnings.filterwarnings("ignore")`
- `logging.disable()`
- Any other mechanism that hides errors or warnings

**Exceptions:** Must be approved by the project owner and logged in `docs/error-handling-exceptions.md` with the file, line, and rationale.

## 3. Naming Convention

Names should be self-explanatory — a reader should roughly understand what the code does from the name alone, without reading the implementation. Prefer noun-first names that describe *what the thing is/acts on* (e.g. `pred_corrector` not `update`, `data_loader` not `load`). When multiple approaches exist, the name should convey *how* they differ (e.g. `sphere_ray_sweep` vs `component_centroid`, not `v1` vs `v2`).

## 4. File Path Convention

In Python scripts, never use relative `../` path strings. Anchor paths using `Path(__file__).resolve().parent` and build all paths from there.

## 5. Function Ordering

Within a script, put higher-level / more general functions on top, detail/helper functions below. The reader should understand the big picture first, not start from implementation details.

## 6. No Single-Use Wrapper Functions

Don't extract a function that is only called once and is just a thin wrapper (a few lines with no meaningful logic). Inline it at the call site. Extract a function only when it is reused, complex enough that a name genuinely aids readability, or needs independent testing.

## 7. Plotting Style

- Use colorblind-friendly colors (Wong palette): e.g. blue `#0072B2`, vermillion `#D55E00`
- Large fonts: titles ~18, axis labels ~16, legends ~14, tick labels ~13
- Sparse x-axis labels — avoid dense/overlapping text
