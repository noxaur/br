import Std

namespace Sibling

-- W and F can be bit strings. No algebraic laws for addition are used.
-- 'next' includes the incoming float accumulator and ordinary computation.
def route {F W : Type} (wide : Bool) (prior next : F) (dst deposit : W) : F × W :=
  if wide then (prior, deposit) else (next, dst)

def dispatch {F W : Type} (anyWide laneWide : Bool) (prior next : F) (dst deposit : W) :
    F × W :=
  if anyWide then route laneWide prior next dst deposit else (next, dst)

theorem healthy {F W : Type} (anyWide : Bool) (prior next : F) (dst deposit : W) :
    dispatch anyWide false prior next dst deposit = (next, dst) := by
  cases anyWide <;> rfl

theorem diverted {F W : Type} (prior next : F) (dst deposit : W) :
    dispatch true true prior next dst deposit = (prior, deposit) := by
  rfl

theorem independent {F W : Type} (left right : Bool) (p q next : F) (dst x y : W) :
    dispatch left false p next dst x = dispatch right false q next dst y := by
  rw [healthy, healthy]

-- A sequence of healthy updates retains the original per-step order.
theorem sequential {F W : Type} (steps : List (Bool × (F → F) × W)) (f : F) (w : W) :
    steps.foldl (fun s e => dispatch e.1 false s.1 (e.2.1 s.1) s.2 e.2.2) (f,w) =
      (steps.foldl (fun x e => e.2.1 x) f, w) := by
  induction steps generalizing f with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.foldl_cons, healthy]
    simpa only [healthy] using ih (hd.2.1 f)

#print axioms healthy
#print axioms diverted
#print axioms independent
#print axioms sequential
end Sibling
