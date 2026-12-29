/-
EfpKernel.lean: the EEG-to-BOLD estimate as a mathematical object.

STATUS: NOT COMPILED. Written 2026-10-01 without a Lean toolchain. Expect
errors on first run; they are errors in this file, not in the mathematics.

WHAT THIS CAN AND CANNOT VALIDATE
Lean checks that the FORM of the function has the properties claimed for it:
it is linear in the EEG input, it does not depend on when the recording
starts, and when the weights split into (band profile) x (time curve) the
estimate equals one combined EEG index passed through one time curve.
Lean cannot check that the learned weights are right about the brain. That
is an empirical question, answered by held-out data, not by proof.

Names marked UNVERIFIED were not found in the text index of Mathlib used to
write this file. They are the additive forms of lemmas that the index does
list in multiplicative form, so they probably exist, but that was not
confirmed.
-/
import Mathlib

open Finset

namespace Efp

-- Number of delays (24 half-second steps) and of frequency bands (10).
variable {L B : ℕ}

/-- The estimate at time step `t` (time counted in half-second steps).
`w k b` is the learned weight for band `b` at `k` steps before the sample.
`z s b` is the strength of band `b` at time step `s`. -/
def estimate (w : Fin L → Fin B → ℝ) (z : ℤ → Fin B → ℝ) (t : ℤ) : ℝ :=
  ∑ k : Fin L, ∑ b : Fin B, w k b * z (t - ((k : ℕ) : ℤ)) b

/-- Adding two EEG inputs adds their estimates. -/
theorem estimate_add (w : Fin L → Fin B → ℝ) (z₁ z₂ : ℤ → Fin B → ℝ) (t : ℤ) :
    estimate w (fun s b => z₁ s b + z₂ s b) t = estimate w z₁ t + estimate w z₂ t := by
  unfold estimate
  simp only [mul_add, Finset.sum_add_distrib]   -- UNVERIFIED: Finset.sum_add_distrib

/-- Scaling the EEG input scales the estimate. -/
theorem estimate_smul (w : Fin L → Fin B → ℝ) (c : ℝ) (z : ℤ → Fin B → ℝ) (t : ℤ) :
    estimate w (fun s b => c * z s b) t = c * estimate w z t := by
  unfold estimate
  simp only [Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_      -- UNVERIFIED: Finset.sum_congr
  refine Finset.sum_congr rfl fun b _ => ?_
  ring

/-- Time invariance: delaying the EEG by `d` steps delays the estimate by `d`. -/
theorem estimate_shift (w : Fin L → Fin B → ℝ) (z : ℤ → Fin B → ℝ) (d t : ℤ) :
    estimate w (fun s b => z (s - d) b) t = estimate w z (t - d) := by
  unfold estimate
  refine Finset.sum_congr rfl fun k _ => ?_      -- UNVERIFIED: Finset.sum_congr
  refine Finset.sum_congr rfl fun b _ => ?_
  have h : t - ((k : ℕ) : ℤ) - d = t - d - ((k : ℕ) : ℤ) := by ring
  show w k b * z (t - ((k : ℕ) : ℤ) - d) b = w k b * z (t - d - ((k : ℕ) : ℤ)) b
  rw [h]

/-- The compact form. If every weight is (time curve at `k`) times (band profile
at `b`), the estimate is the time curve applied to one combined EEG index. -/
theorem estimate_separable (g : Fin L → ℝ) (a : Fin B → ℝ) (z : ℤ → Fin B → ℝ) (t : ℤ) :
    estimate (fun k b => g k * a b) z t
      = ∑ k : Fin L, g k * ∑ b : Fin B, a b * z (t - ((k : ℕ) : ℤ)) b := by
  unfold estimate
  refine Finset.sum_congr rfl fun k _ => ?_      -- UNVERIFIED: Finset.sum_congr
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  ring

/-- The time curve as a difference of two gamma densities, in seconds.
ASSUMPTION, not checked: `ProbabilityTheory.gammaPDFReal a r x` takes shape `a`
and RATE `r`, so a scale `θ` is passed as `1 / θ`. Only the name and the
three-argument signature were confirmed. -/
noncomputable def timeCurve (A k₁ θ₁ Bamp k₂ θ₂ τ : ℝ) : ℝ :=
  A * ProbabilityTheory.gammaPDFReal k₁ (1 / θ₁) τ
    - Bamp * ProbabilityTheory.gammaPDFReal k₂ (1 / θ₂) τ

/-- The fitted whole-brain curve (values measured 2026-10-01, valid for 0 ≤ τ < 12). -/
noncomputable def wholeBrainCurve (τ : ℝ) : ℝ :=
  timeCurve 0.382 1.55 6.14 0.878 3.85 3.48 τ

end Efp
