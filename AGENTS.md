# Chrono Compute Development Guidelines

## Project Overview

## Architecture

## Development Commands

## Planning New Features

## Code Standards

These apply to C++, Slang, Python and CMake alike.

### Comments

- Don't write code comments. Names, structure and whitespace carry the meaning. If a piece of code needs a comment to be understood, rename or restructure it until it doesn't.
- The only exceptions are SPDX license headers and tool directives such as `NOLINT` or `# noqa`.
- Never leave commented-out code behind. Version control keeps the history.

### Whitespace and Layout

- Code should be understandable at a glance. Use blank lines to split a function body into groups of related statements, so each group reads as one step.
- Keep each group about one thing, such as gathering inputs, validating them, doing the work or building the result.
- Use a single blank line between groups, never several.
- Declare variables close to where they are first used, not at the top of the function.
- Order a file top-down like a newspaper. Public, high-level code comes first and the details it relies on follow below it.
- Keep related functions next to each other in a file.

### Functions

- Keep functions a manageable size, small enough to read and understand in one pass without scrolling.
- A function does one thing, and its name says what that thing is.
- Keep a function at one level of abstraction. Don't mix high-level orchestration with low-level bit twiddling in the same body.
- Don't create helper functions preemptively. Extract one only when the same logic is needed in more than one place, or when it names a distinct concept that makes the caller clearly easier to read. Code that is used once and reads fine inline stays inline, grouped with whitespace.
- Prefer few parameters. When a function needs many related values, group them into a struct.
- Avoid boolean flag parameters that switch behavior. Split the function in two or take an enum.
- A function either changes state or answers a question, not both.
- No hidden side effects. A function whose name says it computes something must not also mutate unrelated state.
- Return early on guard conditions instead of nesting the main path.

### Naming

- Names reveal intent. A reader should know what something is and why it exists without needing a comment.
- Use pronounceable, searchable names. Avoid abbreviations except those well established in the domain, such as `bvh`, `fft` or `rng`.
- Functions are verbs or verb phrases, types are nouns.
- Use one word per concept across the codebase. Don't mix `get`, `fetch` and `retrieve` for the same idea.
- Name a complex condition by assigning it to a well-named local variable rather than writing it inline or extracting a one-off helper.
- Replace magic numbers with named constants.

## Code Quality

### Clean Code Practices

These come from Robert C. Martin's *Clean Code*.

- **Don't repeat yourself** — every piece of knowledge has one home. Duplicated logic is the signal to extract a shared function, not before.
- **Small, cohesive classes** — a class has one responsibility, and its members work together toward it. If a class's fields split into groups that never touch each other, it is two classes.
- **Law of Demeter** — talk to immediate collaborators only. Avoid long chains like `a.b().c().d()` that couple a caller to the internals of objects it doesn't own.
- **Error handling is one thing** — don't let error handling bury the main logic. Use the project's error types consistently and fail with a clear message at the point the problem is detected.
- **Don't return or pass null** — prefer references, `std::optional`, empty containers or an error over a null pointer that every caller must check.
- **Separate construction from use** — build objects and wire dependencies in one place, then pass them in rather than creating them deep inside the code that uses them.
- **Keep type switches in one place** — a `switch` over a backend or kind belongs in a single factory or dispatch point, not repeated across the codebase.
- **No dead code** — delete unused functions, parameters, branches and includes.
- **Boy Scout rule** — leave code a little cleaner than you found it, within the scope of the change at hand.
- **Clean tests** — tests are fast, independent, repeatable, self-validating and written alongside the code they cover.

### Clean Design Over Hacks

- Fix the root cause, not the symptom. Before changing code, understand why the problem happens, and change the design at that point rather than patching around it downstream.
- No ad hoc special cases. Don't add a one-off `if` for a particular input, backend or test just to make it pass. If a case is genuinely special, the design should model it explicitly.
- Don't stack workarounds. A fix that needs another fix to work is a sign the design is wrong. Stop, step back and restructure instead of adding another layer.
- When a change doesn't fit cleanly, refactor first so it does, then make the change. Prefer a slightly larger clean change over a small one that leaves the code harder to reason about.
- Never silence a problem to make it go away. Don't swallow errors, loosen tolerances, disable warnings or skip tests to get a green build without understanding and fixing the cause.
- No temporary code. Hacks marked as temporary become permanent, so write it properly the first time or don't merge it.
- If a clean fix is out of scope or needs a design decision, say so and stop rather than landing a hack.

### SOLID Principles

- **Single Responsibility Principle** — a class or module has one reason to change. Keep separate concerns such as resource ownership, scheduling and algorithm logic in separate types.
- **Open/Closed Principle** — code is open for extension but closed for modification. Adding a new backend or algorithm variant should mean adding new code, not editing every existing implementation.
- **Liskov Substitution Principle** — any implementation of an interface must be usable wherever the interface is expected, without the caller knowing which one it has. Every backend honors the same contract, including its errors and determinism guarantees.
- **Interface Segregation Principle** — prefer small, focused interfaces over one large one. A caller shouldn't depend on methods it never uses, so a compute-only consumer shouldn't need to know about ray tracing.
- **Dependency Inversion Principle** — high-level modules depend on abstractions, not on concrete implementations. Algorithms are written against the device abstraction, never against Vulkan, Metal or CUDA directly.

Apply these when they solve a real problem. Introduce an interface when there is a second implementation or a clear need for one, not in anticipation of one, the same way helper functions are only extracted when they earn their place.

## Testing

## Dependencies
