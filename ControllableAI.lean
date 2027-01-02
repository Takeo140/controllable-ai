/-!
  ControllableAI.lean
  Lean blueprint for the controllable AI suite: taint tracking,
  policy-as-code gating, groundedness checks, and budget limits.
  License: Apache 2.0
-/

namespace ControllableAI

/-- Where a piece of content came from. -/
inductive Source where
  | system
  | user
  | tool
  | untrusted
deriving DecidableEq, Repr

/-- A request passing through the LLM control plane. -/
structure Request where
  source : Source
  grounded : Bool
  cost : Nat
  budget : Nat
deriving Repr

/-- Untrusted content is tainted; everything else is clean. -/
def tainted (r : Request) : Bool :=
  r.source == Source.untrusted

/-- The policy gate: allow only clean, grounded, in-budget requests. -/
def allow (r : Request) : Bool :=
  !tainted r && r.grounded && decide (r.cost ≤ r.budget)

theorem allow_not_tainted {r : Request} (h : allow r = true) :
    tainted r = false := by
  unfold allow at h
  simp at h
  exact h.1.1

theorem allow_grounded {r : Request} (h : allow r = true) :
    r.grounded = true := by
  unfold allow at h
  simp at h
  exact h.1.2

theorem allow_within_budget {r : Request} (h : allow r = true) :
    r.cost ≤ r.budget := by
  unfold allow at h
  simp at h
  exact h.2

theorem untrusted_denied {r : Request} (h : r.source = Source.untrusted) :
    allow r = false := by
  unfold allow tainted
  simp [h]

theorem ungrounded_denied {r : Request} (h : r.grounded = false) :
    allow r = false := by
  unfold allow
  simp [h]

theorem over_budget_denied {r : Request} (h : r.budget < r.cost) :
    allow r = false := by
  unfold allow
  simp [Nat.not_le.mpr h]

/-- A neuro-symbolic step: the symbolic guard can only veto, never
    turn a denied request into an allowed one. -/
def guarded (r : Request) (symbolicOk : Bool) : Bool :=
  allow r && symbolicOk

theorem guarded_implies_allow {r : Request} {s : Bool}
    (h : guarded r s = true) : allow r = true := by
  unfold guarded at h
  simp at h
  exact h.1

theorem guard_never_overrides_denial {r : Request} {s : Bool}
    (h : allow r = false) : guarded r s = false := by
  unfold guarded
  simp [h]

end ControllableAI
