import Std
namespace Wide
-- Account for three rounded products plus the accumulator addition.
-- Exact input values are the four already-computed binary32 factors.
def deposit (rnd : Rat → Rat) (acc a b c d : Rat) :=
  rnd (acc + rnd (rnd (rnd (a*b)*c)*d))

theorem modelError (rnd : Rat → Rat) (acc a b c d : Rat) :
    let x := rnd (a*b);
    let y := rnd (x*c);
    let z := rnd (y*d);
    deposit rnd acc a b c d - (acc + a*b*c*d) =
      (x-a*b)*c*d + (y-x*c)*d + (z-y*d) + (rnd (acc+z)-(acc+z)) := by
  dsimp [deposit]
  grind

theorem depositBound (rnd : Rat → Rat) (acc a b c d δ : Rat)
    (h : let x := rnd (a*b);
         let y := rnd (x*c);
         let z := rnd (y*d);
         -δ ≤ (x-a*b)*c*d ∧ (x-a*b)*c*d ≤ δ ∧
         -δ ≤ (y-x*c)*d ∧ (y-x*c)*d ≤ δ ∧
         -δ ≤ z-y*d ∧ z-y*d ≤ δ ∧
         -δ ≤ rnd (acc+z)-(acc+z) ∧ rnd (acc+z)-(acc+z) ≤ δ) :
    let e := deposit rnd acc a b c d - (acc+a*b*c*d);
    -4*δ ≤ e ∧ e ≤ 4*δ := by
  have eq := modelError rnd acc a b c d
  dsimp at *
  grind

-- Conservative binade accounting for nonzero finite positive f32 inputs.
-- Rounded multiplication can increase the output binade by up to two
-- over the sum of input binades, including rounding up to a power of two.
def F32 (e : Int) := -149 ≤ e ∧ e ≤ 127
def Step (x y z : Int) := x+y ≤ z ∧ z ≤ x+y+2
def Normal64 (e : Int) := -1022 ≤ e ∧ e ≤ 1023
theorem range (a b c d x y z : Int) (ha : F32 a) (hb : F32 b)
    (hc : F32 c) (hd : F32 d) (hx : Step a b x) (hy : Step x c y)
    (hz : Step y d z) : Normal64 x ∧ Normal64 y ∧ Normal64 z ∧ -596 ≤ z ∧ z ≤ 514 := by
  unfold F32 Step Normal64 at *
  omega

#print axioms modelError
#print axioms depositBound
#print axioms range
end Wide
