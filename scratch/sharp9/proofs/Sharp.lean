import Std
namespace Sharp

-- Exact integer model of two round-to-nearest products around the f32 cutoff.
-- m*2^-27, u*2^-30, v*2^-37. Allow either result at exact ties.
def Near (m u v : Nat) : Prop :=
  m*m ≤ u*16777216 + 8388608 ∧ u*16777216 ≤ m*m + 8388608 ∧
  u*u ≤ v*8388608 + 4194304 ∧ v*8388608 ≤ u*u + 4194304

theorem cutoff (m u v : Nat) (h : Near m u v) :
    v < 13743895 ↔ m < 13421773 := by
  rcases h with ⟨a,b,c,d⟩
  constructor
  · intro hv
    apply Nat.lt_of_not_ge
    intro hm
    have mm := Nat.mul_le_mul (show 13421773 ≤ m by omega) (show 13421773 ≤ m by omega)
    have hu : 10737419 ≤ u := by omega
    have uu := Nat.mul_le_mul hu hu
    omega
  · intro hm
    have mm := Nat.mul_le_mul (show m ≤ 13421772 by omega) (show m ≤ 13421772 by omega)
    have hu : u ≤ 10737417 := by omega
    have uu := Nat.mul_le_mul hu hu
    omega

theorem thresholds :
    10 * 13421772 < 2^27 ∧ 2^27 < 10 * 13421773 ∧
    2 * (2^37 - 10000 * 13743895 : Nat) < 10000 ∧
    10000 * 13743895 ≤ 2^37 := by decide

theorem ggx (c a s : Rat) (unit : s + c*c = 1) :
    c*c*(a-1)+1 = c*c*a+s := by grind

theorem power (a b : Rat) :
    a*a*(b*b+a*a) + b*b*(a*a+b*b) = (a*a+b*b)*(b*b+a*a) := by grind

def usePanel (sharp front good : Bool) : Bool := sharp && front && good

def emit (active picked : Bool) : Nat :=
  (if active then 1 else 0) + (if !active && picked then 1 else 0)

theorem exactlyOnce (picked : Bool) : emit true picked = 1 := by cases picked <;> rfl
theorem ordinary (picked : Bool) : emit false picked = if picked then 1 else 0 := by cases picked <;> rfl
#print axioms cutoff
#print axioms thresholds
#print axioms ggx
#print axioms power
#print axioms exactlyOnce
#print axioms ordinary
def coord (origin e f u v : Rat) := origin + u*e + v*f

theorem constantCoord (origin u v : Rat) :
    coord origin 0 0 u v = origin := by unfold coord; grind

theorem powerNormalized (a b wa wb : Rat)
    (ha : wa * (a*a+b*b) = a*a)
    (hb : wb * (a*a+b*b) = b*b)
    (nonzero : a*a+b*b ≠ 0) : wa+wb = 1 := by
  have h : (wa+wb-1) * (a*a+b*b) = 0 := by grind
  grind

theorem ggxCross (nx ny nz hx hy hz : Rat)
    (hn : nx*nx + ny*ny + nz*nz = 1)
    (hh : hx*hx + hy*hy + hz*hz = 1) :
    (ny*hz-nz*hy)^2 + (nz*hx-nx*hz)^2 + (nx*hy-ny*hx)^2 +
    (nx*hx+ny*hy+nz*hz)^2 = 1 := by
  have h := congrArg (fun t => t * (hx*hx+hy*hy+hz*hz)) hn
  grind

#print axioms constantCoord
#print axioms powerNormalized
#print axioms ggxCross
theorem roundedDenominator (t e δ : Rat) (pos : 0 ≤ t) (h : -δ ≤ e ∧ e ≤ δ) :
    -(δ * δ + 2*t*δ) ≤ (t+e)^2 - t^2 ∧ (t+e)^2 - t^2 ≤ δ * δ + 2*t*δ := by
  have p := Rat.mul_nonneg (show 0 ≤ δ - e by grind) (show 0 ≤ δ + e by grind)
  have q := Rat.mul_nonneg pos (show 0 ≤ δ - e by grind)
  have r := Rat.mul_nonneg pos (show 0 ≤ δ + e by grind)
  have ee : 0 ≤ e*e := by
    by_cases he : 0 ≤ e
    · exact Rat.mul_nonneg he he
    · have ne : 0 ≤ -e := by grind
      have hne := Rat.mul_nonneg ne ne
      grind
  have s := Rat.mul_nonneg (show 0 ≤ δ by grind) (show 0 ≤ δ by grind)
  grind

theorem translated (a o d t : Rat) : (a-o)-d*t = a-(o+d*t) := by grind

-- Rounding model: local delta has subtraction, travel and final error.
theorem localBound (a o d t u v w δ : Rat)
    (hu : -δ ≤ u ∧ u ≤ δ) (hv : -δ ≤ v ∧ v ≤ δ) (hw : -δ ≤ w ∧ w ≤ δ) :
    let err := ((a-o+u)-(d*t+v)+w) - (a-(o+d*t));
    -3*δ ≤ err ∧ err ≤ 3*δ := by
  dsimp
  grind

theorem localExact (a o d t shift : Rat) :
    ((a+shift)-(o+shift))-d*t = (a-o)-d*t := by grind
#print axioms localBound
#print axioms localExact
#print axioms translated
#print axioms roundedDenominator
-- Algorithms on exact rationals. Only compare algebraic probabilities,
-- not an assertion about the distribution of an implemented random generator.
def powerWeight (a b : Rat) : Rat := 1 / (1 + (b/a)*(b/a))

theorem ratioPower (a b r w : Rat) (_ha : a ≠ 0)
    (hr : r*a=b) (hw : w*(1+r*r)=1) :
    w*(a*a+b*b) = a*a := by
  have h := congrArg (fun x => x*(a*a)) hw
  grind

theorem partition (a b r s w z : Rat) (_ha : a ≠ 0) (hb : b ≠ 0)
    (hn : a*a+b*b ≠ 0) (hr : r*a=b) (hs : s*b=a)
    (hw : w*(1+r*r)=1) (hz : z*(1+s*s)=1) :
    w+z=1 := by
  have hw' := ratioPower a b r w _ha hr hw
  have hz' := ratioPower b a s z hb hs hz
  apply powerNormalized a b w z hw' _ hn
  grind

-- No division when the area sample is the sole supported strategy.
theorem zeroOther (a : Rat) (_ha : a ≠ 0) : powerWeight a 0 = 1 := by
  unfold powerWeight
  grind

def dispatch (mapped : Bool) (m : Nat) : Bool := mapped || decide (m < 13421773)
theorem conservative (mapped : Bool) (m u v : Nat) (h : Near m u v)
    (off : dispatch mapped m = false) : mapped = false ∧ 13743895 ≤ v := by
  have hc := cutoff m u v h
  unfold dispatch at off
  cases mapped <;> simp_all <;> omega

#print axioms ratioPower
#print axioms partition
#print axioms zeroOther
#print axioms conservative
-- Correspondence of the algebraic two-weight calculation to the explicit
-- division sequence, assuming nonzero densities and positive denominators.
theorem executableWeight (a b : Rat) (ha : a ≠ 0)
    (hn : 1 + (b/a)*(b/a) ≠ 0) :
    powerWeight a b * (a*a + b*b) = a*a := by
  apply ratioPower a b (b/a) _ ha
  · grind
  · unfold powerWeight
    grind

def sampledVector (a o d t : Rat) (fixed : Bool) (f : Rat) :=
  let anchor := if fixed then f else o
  let travel := if fixed then 0 else d*t
  (a-anchor)-travel

theorem vectorCorrect (a o d t f : Rat) (fixed : Bool) (h : fixed = true → f = o+d*t) :
    sampledVector a o d t fixed f = a-(o+d*t) := by
  cases fixed <;> unfold sampledVector <;> grind

-- Rational model of per-operation rounding for the executable difference.
-- Each error is the signed difference of the corresponding rounded operation
-- from the exact value on its *rounded* inputs.
def roundedLocal (rnd : Rat → Rat) (a o d t : Rat) :=
  rnd (rnd (a-o) - rnd (d*t))
theorem roundTrip (rnd : Rat → Rat) (a o d t δ : Rat)
    (hu : -δ ≤ rnd (a-o)-(a-o) ∧ rnd (a-o)-(a-o) ≤ δ)
    (hv : -δ ≤ rnd (d*t)-(d*t) ∧ rnd (d*t)-(d*t) ≤ δ)
    (hw : let x := rnd (a-o)-rnd (d*t); -δ ≤ rnd x-x ∧ rnd x-x ≤ δ) :
    let err := roundedLocal rnd a o d t - (a-(o+d*t)); -3*δ ≤ err ∧ err ≤ 3*δ := by
  unfold roundedLocal
  dsimp at *
  grind

#print axioms roundTrip
#print axioms vectorCorrect
#print axioms executableWeight
-- The rounded high sum and first subtraction are arbitrary. Error here
-- arises from the four operations following those two intermediates.
def recenter (rnd : Rat → Rat) (o v : Rat) : Rat × Rat :=
  let hi := rnd (o+v)
  let part := rnd (hi-o)
  (hi, rnd (rnd (o-rnd (hi-part)) + rnd (v-part)))

def Within (rnd : Rat → Rat) (δ x : Rat) : Prop := -δ ≤ rnd x - x ∧ rnd x - x ≤ δ

theorem recenterBound (rnd : Rat → Rat) (o v δ : Rat)
    (valid : let hi := rnd (o+v); let part := rnd (hi-o);
      Within rnd δ (hi-part) ∧ Within rnd δ (o-rnd (hi-part)) ∧
      Within rnd δ (v-part) ∧ Within rnd δ (rnd (o-rnd (hi-part)) + rnd (v-part))) :
    let p := recenter rnd o v
    let e := p.1 + p.2 - (o+v);
    -4*δ ≤ e ∧ e ≤ 4*δ := by
  rcases valid with ⟨e1,e2,e3,e4⟩
  unfold Within at *
  dsimp [recenter] at *
  grind

-- Reference-guard extraction from input fields. An ordinary scene must have
-- no potentially sharp frame, including texture overrides.
structure Frame where
  principled : Bool
  mapped : Bool
  m : Nat

def eligible (f : Frame) : Bool := f.principled && dispatch f.mapped f.m

theorem ordinaryScene (frames : List Frame) (quiet : frames.any eligible = false)
    (f : Frame) (member : f ∈ frames) (hp : f.principled = true)
    (u v : Nat) (h : Near f.m u v) : f.mapped = false ∧ 13743895 ≤ v := by
  have he : eligible f = false := by
    cases hh : eligible f with
    | false => rfl
    | true =>
      have hyes : frames.any eligible = true := List.any_eq_true.mpr ⟨f,member,hh⟩
      simp [quiet] at hyes
  simp [eligible,hp] at he
  exact conservative f.mapped f.m u v h he

#print axioms recenterBound
#print axioms ordinaryScene
end Sharp

namespace Sharp
-- Model the second contribution after the area sum has already been computed.
-- A failed PDF or nonfinite weight is none. No operation mutates the sampler.
def eagerTerm {D W R : Type} (sample : Option D) (weight : D → Option W)
    (visible : D → Bool) (add : D → W → R) (base : R) : R :=
  match sample.bind (fun d => (weight d).map (fun w => (d,w))) with
  | none => base
  | some (d,w) => if visible d then add d w else base

def deferredTerm {D W R : Type} (sample : Option D) (weight : D → Option W)
    (visible : D → Bool) (add : D → W → R) (base : R) : R :=
  match sample with
  | none => base
  | some d =>
    if visible d then
      match weight d with
      | none => base
      | some w => add d w
    else base

theorem deferredEq {D W R : Type} (sample : Option D) (weight : D → Option W)
    (visible : D → Bool) (add : D → W → R) (base : R) :
    eagerTerm sample weight visible add base = deferredTerm sample weight visible add base := by
  cases sample with
  | none => rfl
  | some d =>
    cases hw : weight d <;> cases hv : visible d <;>
      simp [eagerTerm, deferredTerm, hw, hv]

#print axioms deferredEq
end Sharp

namespace Sharp
def blend (a b x : Rat) := (1-x)*a+x*b
def margin (r : Rat) := 10*r-1

theorem blendMargin (a b x : Rat) :
    blend (margin a) (margin b) x = margin (blend a b x) := by
  unfold blend margin
  grind

theorem marginSign (r side δ : Rat)
    (h : -δ ≤ side-margin r ∧ side-margin r ≤ δ)
    (gap : margin r < -δ ∨ δ < margin r) :
    side < 0 ↔ 10*r < 1 := by
  unfold margin at *
  grind

-- Scale roughness by 2^27. The two neighboring floats have numerators
-- 13421772 and 13421773, and their exact signed margins scale to -8 and 2.
theorem adjacent (x : Rat) :
    10 * blend 13421772 13421773 x < 134217728 ↔ 5*x < 4 := by
  unfold blend
  grind

#print axioms blendMargin
#print axioms marginSign
#print axioms adjacent
end Sharp
