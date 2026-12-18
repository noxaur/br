# Research decisions

Follow [project priorities](../AGENTS.md) and [public test rules](blackbox.md).
Preserve the failing replay, rejected approach, reason and condition for revisiting it.

Mathematical research requires Lean 4 proofs covering assumptions, equations, approximation, floating-point bounds and executable correspondence.
Audit dependencies. No `sorry`, `admit` or unproved custom axioms. Keep unverified paths experimental.

Performance work remains paused. If resumed, require matched quality and end-to-end evidence including setup, correction costs and peak memory. Separate cold and reused runs.
