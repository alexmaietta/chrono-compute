# Development Guidelines

## Code Standards

These apply to C++, Slang, Python and CMake alike.

### Comments

- No code comments. If code needs one, rename or restructure it instead.
- Exceptions are SPDX license headers, closing namespace comments such as `}  // namespace chrono_compute`, which clang-format maintains, and tool directives such as `NOLINT` or `# noqa`.
- No commented-out code.

### Whitespace and Layout

- Code should be understandable at a glance. Use blank lines to split a function body into groups of related statements, each reading as one step.
- Keep each group about one thing, such as gathering inputs, validating them, doing the work or building the result.
- Use a single blank line between groups, never several.
- Declare variables near their first use.

### Files

- Types that only exist for one class, such as its options, enums, results and scope guards, live in its header.
- Private state and helpers live in the owner's source. When several sources in a folder need them, they share one private header for that folder.
- A family of free functions, such as every variant of scan, is one file named for the family.
- Slang files are grouped by theme, since a Slang file is a module or part of one. The kernels of one algorithm share a file.
- Every backend has the same set of files, one per concept of the backend contract.
- A file under about 30 lines folds into its owner, and one over about 500 lines splits along a concept.
- Tests mirror the files they test.

### Functions

- Small enough to read in one pass. One thing, at one level of abstraction, named for what it does.
- Extract a helper only when logic is reused or it names a distinct concept that clearly helps the caller.
- Never wrap a one-line call, such as a single `fmt::format`, in a helper. Inline it at each use, even when it repeats.
- Few parameters. Group related values into a struct. No boolean flags that switch behavior, split the function or take an enum.
- Either change state or answer a question, never both. No hidden side effects.
- Return early on guard conditions.

### Naming

- Names reveal intent and are pronounceable and searchable. Only use well-established abbreviations such as `bvh`, `fft` or `rng`.
- Functions are verbs, types are nouns.
- One word per concept. Don't mix `get`, `fetch` and `retrieve`.
- Name complex conditions with a local variable.
- No magic numbers, use named constants.
- Declare a constant in the narrowest scope that uses it, usually as a local in the one function that needs it. Lift it to file or namespace scope only when several functions share it or it is a well-known value such as pi. Never hoist every constant to the top of a file by reflex.
- Don't name values that are clear as written, such as `0`, `1`, `2.0f * x` or a literal that is already spelled by its expression (`1.0f / 12.0f`).
- Private member variables start with `m_`, such as `m_device`. Public struct fields have no prefix.
- Names have no `Ch` prefix, such as `chrono_compute::Device`.
- The core API lives directly in the `chrono_compute` namespace. Each library has its own namespace inside it, such as `chrono_compute::utils`. A name's namespace follows the Python module it belongs to, not the folder its code sits in, so folders can be finer than namespaces.

### Python Bindings

- Everything public in C++ has a 1 to 1 Python binding. The core namespace binds to the top of the package and each library namespace to the matching submodule, such as `cc.zeros` for `chrono_compute::Zeros` and `cc.utils.array_sum` for `chrono_compute::utils::ArraySum`.
- Functions, methods and properties are snake_case, types keep their C++ names and enum values are UPPER_CASE. Arrays and the value types kernels use are lowercase, such as `cc.array`, `cc.vec3`, `cc.mat33` and `cc.float32`.
- No docstrings. They are comments by another name, and the names and stub signatures carry the meaning.
- Bind a public API in the same change that adds it, with a test in `tests/python`.
- Only C++ plumbing that means nothing in Python stays unbound, such as templates like `Span` and the C ABI.

## Code Quality

### Clean Code

- **DRY** - every piece of knowledge has one home.
- **Small, cohesive classes** - one responsibility. Fields that split into unrelated groups mean two classes.
- **Law of Demeter** - talk to immediate collaborators only, no `a.b().c().d()` chains.
- **Layers point down** - `runtime` includes none of the other folders, and `math`, `autodiff`, `spatial`, `image` and `collections` build on it.
- **Vendor code in one place** - calls to CUDA, HIP, Vulkan and Metal appear only in one backend folder per vendor. Everything else goes through the shared backend interface.
- **Errors** - don't let error handling bury the main logic. Use the project's error types and fail clearly where the problem is detected.
- **No null** - prefer references, `std::optional`, empty containers or an error.
- **Separate construction from use** - wire dependencies in one place and pass them in.
- **One type switch** - a `switch` over a backend or kind lives in a single factory or dispatch point.
- **No dead code** - delete unused functions, parameters, branches and includes.
- **Boy Scout rule** - leave touched code a little cleaner, within scope.
- **Clean tests** - fast, independent, repeatable, self-validating and written with the code.

### Clean Design Over Hacks

- Fix the root cause in the design, not the symptom downstream.
- No ad hoc special cases for a particular input, backend or test. Model genuinely special cases explicitly.
- Don't stack workarounds. If a fix needs another fix, restructure.
- If a change doesn't fit cleanly, refactor first.
- Never silence a problem by swallowing errors, loosening tolerances, disabling warnings or skipping tests.
- No temporary code.
- If a clean fix is out of scope or needs a design decision, say so and stop.

### SOLID

- **Single responsibility** - keep concerns like resource ownership, scheduling and algorithm logic in separate types.
- **Open/closed** - a new backend or algorithm variant means new code, not edits to every existing implementation.
- **Liskov substitution** - every backend honors the same contract, including errors and determinism.
- **Interface segregation** - small, focused interfaces. A compute-only consumer shouldn't know about ray tracing.
- **Dependency inversion** - algorithms target the runtime's backend interface, never CUDA, HIP or Metal directly.

Apply these to real problems. Introduce an interface only when there is a second implementation or a clear need for one.

## Testing

- Tests are fast. Use the smallest inputs that exercise the behavior, and keep the whole suite quick enough to run on every change.
- Maximize impact per second of runtime. Each test covers distinct behavior or code paths, with no near-duplicates.
- Test behavior through the public interface, not implementation details, so refactors don't break tests.
- Every bug fix comes with a regression test that fails before the fix and passes after. Keep it as small and fast as the rest of the suite.
- Tests are deterministic. Use fixed seeds, no sleeps or timing assumptions, and no dependence on test order.
- Assertions are specific. A failure should point at what broke without needing a debugger.
- Prefer many small unit tests over few large integration tests. Add a slower test only when a faster one can't catch the problem.
- Every captured path has a replay-versus-eager test, and every batched path a test that one world alone matches the same world in a batch.
- Every differentiable kernel has a test that checks its gradients against finite differences.
- Every path that promises run-to-run determinism has a test that runs it twice and compares the bits.
