# RFC-026: LLM Dynamic Plan DAG (bounded)

- **Status:** Accepted (Wave 3 / P3-7)
- **Date:** 2026-11-30
- **Reverses:** RFC-007 non-goal「首期不做 LLM 动态拆图」**under hard caps only**
- **Depends:** RFC-007 TaskPool, RFC-012 Subagent, P2-3 defaults, P0-1 gates
- **P3:** P3-7

## Motivation

ControlPlane today only emits **template** DAGs. Complex planning/analysis tasks that already opt into TaskPool still get fixed step shapes. We want an LLM-authored DAG **without** unbounded fan-out, cycles, or “fake completed” plans.

## Decision

1. **Opt-in:** `OPENINTJ_DYNAMIC_PLAN=1` (default off — template path unchanged).
2. **Caps (env):**
   - `OPENINTJ_DYNAMIC_PLAN_MAX_NODES` (default 8, hard clamp 16)
   - `OPENINTJ_DYNAMIC_PLAN_MAX_DEPTH` (default 4, hard clamp 8)
   - `OPENINTJ_DYNAMIC_PLAN_ACTIONS` (comma list; default conservative whitelist including `delegate_task`)
3. **Flow:** `ControlPlane.processInputDynamic` → validate JSON DAG → `PlanGraph` → existing `planGraphToTaskGraph` → TaskPool.
4. **Subagent:** steps with `action=delegate_task` may spawn via RFC-012 spawner (CLI wired); otherwise Tao worker runs the step description.
5. **Fallback:** any schema/cap/cycle/LLM failure → **template** plan (`source: template_fallback`). Never invent success.
6. **Anti fake-completion:** validated steps always `status=pending`; planner prompt forbids claiming work already done.

## Non-goals

- Uncapped LLM plans
- Cross-process / k8s scheduling
- Replacing GoalParser intent detection
- Default-on dynamic plan in production without ops review

## Evidence

- `ts/packages/planes/control/src/dynamic-planner.ts`
- CLI / server / desktop TaskPool path uses `processInputDynamic`
- Unit tests: caps, cycle, depth, pending-only, fallback

## Relation to RFC-007

RFC-007 remains the TaskPool execution contract. This RFC **only** opens an alternate **plan source** behind caps + opt-in; template DAG stays the default and the fallback.
