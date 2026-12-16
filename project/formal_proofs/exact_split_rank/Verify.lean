/-
Breeze Formal Verification Pilot — Target 3:
  Source: pyconformal/src/pyconformal/_quantile.py (`_exact_split_rank` & `conformal_quantile`, lines 32–77)
  Lane:   breeze (Meta code-proof / LHL on Lean 4.35)

Establishes a kernel-checked theorem (`pyconformal_exact_rank_ok`) across ALL
calibration sizes `n >= 1` and ALL rational miscoverage levels `alpha = p / q`
with `0 < p < q` (`0 < alpha < 1`):
  1. `1 <= k <= n + 1` (exact rank never underflows or overflows `n + 1`),
  2. When `returned_inf = 0` (`k <= n`), `0 <= idx < n` where `idx = k - 1`
     (guarantees `np.partition(scores, k - 1)[k - 1]` is ALWAYS in-bounds),
  3. `returned_inf = 1 <-> (n + 1) * p < q` (returns `+inf` iff `(n+1)*alpha < 1`,
     the exact finite-sample refusal threshold),
  4. `k * q >= (n + 1) * (q - p)` AND `(k - 1) * q < (n + 1) * (q - p)`
     (proves `k` is the exact minimal ceiling satisfying `k / (n+1) >= 1 - alpha`,
     preserving Vovk's finite-sample exchangeability guarantee).
-/
import LHL.Notation
import LHL.WfCheck
import LHL.WP.WPHelpers
import LHL.WP.WPSoundAndComplete
import LHL.Interp.Entry

namespace Empire.Breeze.PyConformalExactRank

open LHL LHL.WP LHL.Interp

/-! ## Exact Integer Encoding of `math.ceil((n + 1) * (1 - Fraction(p, q)))`

For positive integers `num = (n + 1) * (q - p) > 0` and `q > 0`,
`ceil(num / q) = (num + q - 1) / q` under truncated/Euclidean integer division.
-/

def exactSplitRank : Proc where
  params := ["n", "p", "q"]
  locals := ["num"]
  body :=
    "num" ::= (V "n" + 1) * (V "q" - V "p") ;;
    RETURN ((V "num" + V "q" - 1) / V "q")

def main : Proc where
  params := []
  locals := ["k"]
  body :=
    "k" ::= CALL "exact_split_rank" [G "n", G "p", G "q"] ;;
    G "k" ::= V "k" ;;
    IF (V "k" >? G "n")
      (G "returned_inf" ::= 1 ;; G "idx" ::= -1)
      (G "returned_inf" ::= 0 ;; G "idx" ::= V "k" - 1)

def prog : Program where
  ints := ["n", "p", "q", "k", "returned_inf", "idx"]
  arrays := []
  procs := [("main", main), ("exact_split_rank", exactSplitRank)]
  main := "main"

example : checkProgram prog = true := by decide

def exactRankSpec : Spec where
  pre := fun σ =>
    σ.gv "n" ≥ 1 ∧ 0 < σ.gv "p" ∧ σ.gv "p" < σ.gv "q"
  post := fun σ e =>
    let n := σ.gv "n"
    let p := σ.gv "p"
    let q := σ.gv "q"
    let k := e.state.gv "k"
    let inf := e.state.gv "returned_inf"
    let idx := e.state.gv "idx"
    -- 1. Rank bounds
    1 ≤ k ∧ k ≤ n + 1 ∧
    -- 2. In-bounds 0-indexed array access whenever finite
    (inf = 0 → 0 ≤ idx ∧ idx < n ∧ idx = k - 1) ∧
    -- 3. Exact finite-sample refusal condition: k > n <-> (n+1)*alpha < 1
    (inf = 1 ↔ (n + 1) * p < q) ∧
    -- 4. Exact ceiling characterization: minimal k with k/(n+1) >= 1 - alpha
    k * q ≥ (n + 1) * (q - p) ∧
    (k - 1) * q < (n + 1) * (q - p)

/-- Helper arithmetic lemma for positive integer ceiling division `(num + q - 1) / q`. -/
private theorem ceil_div_bounds (n p q : Int) (hn : n ≥ 1) (hp : 0 < p) (hpq : p < q) :
    let num := (n + 1) * (q - p)
    let k := (num + q - 1) / q
    1 ≤ k ∧ k ≤ n + 1 ∧
    (k > n ↔ (n + 1) * p < q) ∧
    k * q ≥ num ∧ (k - 1) * q < num := by
  intro num k
  have hq : 0 < q := by omega
  have hqp : 0 < q - p := by omega
  have hnum_pos : 0 < num := Int.mul_pos (by omega) hqp
  have hnum_le : num ≤ (n + 1) * q - (n + 1) := by
    have h1 : (n + 1) * (q - p) = (n + 1) * q - (n + 1) * p := Int.mul_sub (n + 1) q p
    have h2 : (n + 1) * 1 ≤ (n + 1) * p := Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
    omega
  have hdiv : q * k + (num + q - 1) % q = num + q - 1 := Int.mul_ediv_add_emod (num + q - 1) q
  have hmod_ge : 0 ≤ (num + q - 1) % q := Int.emod_nonneg (num + q - 1) (by omega)
  have hmod_lt : (num + q - 1) % q < q := Int.emod_lt_of_pos (num + q - 1) hq
  have hkq_ge : k * q ≥ num := by
    have : q * k = k * q := Int.mul_comm q k
    omega
  have hkq_lt : (k - 1) * q < num := by
    have : (k - 1) * q = q * k - q := by
      rw [Int.sub_mul, Int.one_mul, Int.mul_comm]
    omega
  have hk_ge1 : 1 ≤ k := Classical.byContradiction fun h => by
    have hk0 : k ≤ 0 := by omega
    have : k * q ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg hk0 (by omega)
    omega
  have hk_le : k ≤ n + 1 := Classical.byContradiction fun h => by
    have hge : k - 1 ≥ n + 1 := by omega
    have hmul : (n + 1) * q ≤ (k - 1) * q := Int.mul_le_mul_of_nonneg_right hge (by omega)
    omega
  have href : k > n ↔ (n + 1) * p < q := by
    have h1 : num = (n + 1) * q - (n + 1) * p := Int.mul_sub (n + 1) q p
    have hnq : (n + 1) * q = n * q + q := by rw [Int.add_mul, Int.one_mul]
    constructor
    · intro hkn
      have hkn1 : k - 1 ≥ n := by omega
      have hmul : n * q ≤ (k - 1) * q := Int.mul_le_mul_of_nonneg_right hkn1 (by omega)
      omega
    · intro hlt
      exact Classical.byContradiction fun hle => by
        have hkn : k ≤ n := by omega
        have hmul : k * q ≤ n * q := Int.mul_le_mul_of_nonneg_right hkn (by omega)
        omega
  exact ⟨hk_ge1, hk_le, href, hkq_ge, hkq_lt⟩

def exactSplitRankSpec : Contract :=
  .returning
    (fun i => match i.2 with
      | [n, p, q] => n ≥ 1 ∧ 0 < p ∧ p < q
      | _ => False)
    (fun i v γ' => match i.2 with
      | [n, p, q] => γ' = i.1 ∧ v = ((n + 1) * (q - p) + q - 1) / q
      | _ => False)

def specs : List (PName × Contract) := [("exact_split_rank", exactSplitRankSpec)]

theorem body_exact_split_rank :
    ProcWp (specContracts prog.table specs) exactSplitRankSpec prog.table "exact_split_rank" := by
  refine ⟨exactSplitRank, rfl, fun ⟨γ, vs⟩ hlen hpre => ?_⟩
  match vs, hlen with
  | [n, p, q], _ =>
    simp only [exactSplitRank, exactSplitRankSpec, Contract.returning] at hpre ⊢
    obtain ⟨hn, hp, hpq⟩ := hpre
    have hq0 : q ≠ 0 := by omega
    wp_steps [hq0]
    exact ⟨rfl, rfl⟩

theorem bodies (p : PName) (s : Contract) (hs : specOf specs p = some s) :
    ProcWp (specContracts prog.table specs) s prog.table p := by
  simp only [specs, specOf] at hs
  split at hs
  · cases hs; subst_vars; exact body_exact_split_rank
  · cases hs

theorem pyconformal_exact_rank_ok : Holds exactRankSpec prog := by
  refine holds_of_specs (specs := specs) bodies ⟨_, rfl, fun σ₀ _ hpre => ?_⟩
  simp only [main]
  obtain ⟨hn, hp, hpq⟩ := hpre
  wp_call
  case pre =>
    simp [hn, hp, hpq]
  case post =>
    intro v γ' ⟨hγ, hv⟩
    wp_steps
    wp_if hgt
    · wp_steps; wp_eval at *; subst_vars
      have hb := ceil_div_bounds (σ₀.gv "n") (σ₀.gv "p") (σ₀.gv "q") hn hp hpq
      simp only [exactRankSpec] at *
      wp_arith
    · wp_steps; wp_eval at *; subst_vars
      have hb := ceil_div_bounds (σ₀.gv "n") (σ₀.gv "p") (σ₀.gv "q") hn hp hpq
      simp only [exactRankSpec] at *
      wp_arith

#print axioms pyconformal_exact_rank_ok

end Empire.Breeze.PyConformalExactRank
