/-
  VLDGenomicAlgebra.lean
  Wave 3 — Axiomatic Category & Compositional Algebra of Genomic Tensors
  Date: 2026-12-13
  Zero external dependencies (pure Lean 4 core / Init).
  Exact integer & Q16.16 fixed-point arithmetic (zero floating-point types).
-/

namespace VLDGenomicAlgebra

/-! ## 0. Exact Q16.16 Fixed-Point Arithmetic Primitives -/

/-- Scale factor S = 2^16 = 65536 for Q16.16 fixed-point integers. -/
def Q16_SCALE : Nat := 65536

/-- Ceiling multiplication in Q16.16: ⌈(a * b) / 2^16⌉ for sound Zonotope upper bounds. -/
def q16MulCeil (a b : Nat) : Nat :=
  (a * b + (Q16_SCALE - 1)) / Q16_SCALE

/-- Exact soundness of ceiling Q16.16 multiplication: a * b ≤ q16MulCeil a b * Q16_SCALE. -/
theorem q16MulCeil_sound (a b : Nat) :
    a * b ≤ q16MulCeil a b * Q16_SCALE := by
  unfold q16MulCeil Q16_SCALE
  have hpos : (65536 : Nat) > 0 := by decide
  have hdiv := Nat.div_add_mod (a * b + 65535) 65536
  have hmod : (a * b + 65535) % 65536 ≤ 65535 := by
    have hlt := Nat.mod_lt (a * b + 65535) hpos
    omega
  omega

/-- Monotonicity of ceiling Q16.16 multiplication in both arguments. -/
theorem q16MulCeil_mono {a₁ a₂ b₁ b₂ : Nat} (ha : a₁ ≤ a₂) (hb : b₁ ≤ b₂) :
    q16MulCeil a₁ b₁ ≤ q16MulCeil a₂ b₂ := by
  unfold q16MulCeil
  apply Nat.div_le_div_right
  have hmul : a₁ * b₁ ≤ a₂ * b₂ := Nat.mul_le_mul ha hb
  omega

/-! ## 1. Axiomatic Structure of a Genomic Tensor (Category GTN & Lax Monoidal Functor) -/

/-- Algebraic codec tags for sealed genomic tensor loci. -/
inductive CodecTag where
  | ID
  | ABSORBED_DPLUS
  | FWHT_Q4G32
  | FWHT_TERNARY5
  | DUAL_CONSENSUS_Q4
  | KOOPMAN_JUMP
  | COMPOSITE
  | K3_FAIL
  deriving DecidableEq, Repr

/-- Object of Category GTN: Q16.16 Zonotope-enriched space (Z^d, G, rho). -/
structure ZonoSpace where
  dim      : Nat       -- Ambient dimension d
  genCount : Nat       -- Number of zonotope generators m in G ∈ Z^{d × m}
  rho      : Nat       -- Exact Q16.16 zonotope error radius ρ ≥ 0
  deriving DecidableEq, Repr

/-- Parallel monoidal product ⊗ on ZonoSpace (direct sum of spaces, additive ℓ1/Minkowski radius). -/
def ZonoSpace.tensor (A B : ZonoSpace) : ZonoSpace :=
  { dim      := A.dim + B.dim
    genCount := A.genCount + B.genCount
    rho      := A.rho + B.rho }

/-- Monoidal unit I in GTN. -/
def ZonoSpace.unit : ZonoSpace :=
  { dim := 0, genCount := 0, rho := 0 }

theorem ZonoSpace.tensor_assoc (A B C : ZonoSpace) :
    (A.tensor B).tensor C = A.tensor (B.tensor C) := by
  cases A; cases B; cases C
  simp [ZonoSpace.tensor, Nat.add_assoc]

theorem ZonoSpace.unit_left (A : ZonoSpace) :
    ZonoSpace.unit.tensor A = A := by
  cases A
  simp [ZonoSpace.tensor, ZonoSpace.unit]

theorem ZonoSpace.unit_right (A : ZonoSpace) :
    A.tensor ZonoSpace.unit = A := by
  cases A
  simp [ZonoSpace.tensor, ZonoSpace.unit]

/-- Valid sealed algebraic locus (codec, payload, istar8_seal, val5_hash, zono_lip). -/
structure ValidLocus where
  codec       : CodecTag
  payloadHash : Nat     -- Canonical commitment to integer payload
  istar8Seal  : Nat     -- 8-bit / 2I-Feistel integrity seal
  val5Hash    : Nat     -- 5-lane validation hash
  zonoLip     : Nat     -- Exact Q16.16 Lipschitz constant L_f ≥ 0
  zonoEps     : Nat     -- Intrinsic Q16.16 quantization/approximation radius ε_f ≥ 0
  deriving DecidableEq, Repr

/-- Kleene K_3 fail-closed morphism in Category GTN. -/
inductive GTNMorphism where
  | valid (locus : ValidLocus) : GTNMorphism
  | k3Fail                     : GTNMorphism
  deriving DecidableEq, Repr

/-- Sequential composition of valid loci: multiplicative Lipschitz + Zonotope triangle closure. -/
def composeValid (f g : ValidLocus) : ValidLocus :=
  { codec       := CodecTag.COMPOSITE
    payloadHash := f.payloadHash * 31 + g.payloadHash
    istar8Seal  := (f.istar8Seal + g.istar8Seal) % 256
    val5Hash    := f.val5Hash * 17 + g.val5Hash
    zonoLip     := q16MulCeil f.zonoLip g.zonoLip
    zonoEps     := q16MulCeil f.zonoLip g.zonoEps + f.zonoEps }

/-- Kleene K_3 fail-closed sequential composition f ∘ g. -/
def composeGTN : GTNMorphism → GTNMorphism → GTNMorphism
  | GTNMorphism.k3Fail, _                    => GTNMorphism.k3Fail
  | _, GTNMorphism.k3Fail                    => GTNMorphism.k3Fail
  | GTNMorphism.valid f, GTNMorphism.valid g => GTNMorphism.valid (composeValid f g)

/-- Kleene K_3 fail-closed monoidal product f ⊗ g. -/
def tensorGTN : GTNMorphism → GTNMorphism → GTNMorphism
  | GTNMorphism.k3Fail, _                    => GTNMorphism.k3Fail
  | _, GTNMorphism.k3Fail                    => GTNMorphism.k3Fail
  | GTNMorphism.valid f, GTNMorphism.valid g =>
      GTNMorphism.valid
        { codec       := CodecTag.COMPOSITE
          payloadHash := f.payloadHash + g.payloadHash
          istar8Seal  := (f.istar8Seal + g.istar8Seal) % 256
          val5Hash    := f.val5Hash + g.val5Hash
          zonoLip     := Nat.max f.zonoLip g.zonoLip
          zonoEps     := f.zonoEps + g.zonoEps }

/-! ### Law 1(c): Kleene K_3 Fail-Closed Absorbing Element -/

theorem k3_left_absorbing (f : GTNMorphism) :
    composeGTN GTNMorphism.k3Fail f = GTNMorphism.k3Fail := by
  cases f <;> rfl

theorem k3_right_absorbing (f : GTNMorphism) :
    composeGTN f GTNMorphism.k3Fail = GTNMorphism.k3Fail := by
  cases f <;> rfl

theorem k3_idempotent :
    composeGTN GTNMorphism.k3Fail GTNMorphism.k3Fail = GTNMorphism.k3Fail := rfl

theorem k3_tensor_left_absorbing (f : GTNMorphism) :
    tensorGTN GTNMorphism.k3Fail f = GTNMorphism.k3Fail := by
  cases f <;> rfl

theorem k3_tensor_right_absorbing (f : GTNMorphism) :
    tensorGTN f GTNMorphism.k3Fail = GTNMorphism.k3Fail := by
  cases f <;> rfl

/-! ### Law 1(a): ABSORBED_DPLUS ∘ FWHT_Q4G32 Exact Invariance (0 Approximation Penalty) -/

/-- Exact dot product of quantized group nibbles with Hadamard-transformed input. -/
def groupDot : List Int → List Int → Int
  | [], _             => 0
  | _, []             => 0
  | q :: qs, x :: xs  => q * x + groupDot qs xs

/-- Separate norm + projection: γ * (∑_g s_g * dot(q_g, hx_g)). -/
def separateDPlusFWHT (gamma : Int) : List (Int × List Int × List Int) → Int
  | []                 => 0
  | (s, q, hx) :: rest => gamma * (s * groupDot q hx) + separateDPlusFWHT gamma rest

/-- Absorbed D_+ into group scales: ∑_g (γ * s_g) * dot(q_g, hx_g). -/
def absorbedDPlusFWHT (gamma : Int) : List (Int × List Int × List Int) → Int
  | []                 => 0
  | (s, q, hx) :: rest => (gamma * s) * groupDot q hx + absorbedDPlusFWHT gamma rest

/-- Theorem 1(a): ABSORBED_DPLUS ∘ FWHT_Q4G32 has 0 approximation penalty vs separate norm + proj. -/
theorem absorbed_dplus_fwht_exact_invariance
    (gamma : Int) (groups : List (Int × List Int × List Int)) :
    absorbedDPlusFWHT gamma groups = separateDPlusFWHT gamma groups := by
  induction groups with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨s, q, hx⟩
    simp only [absorbedDPlusFWHT, separateDPlusFWHT, ih, Int.mul_assoc]

/-! ### Law 1(b): Zonotope Triangle & Multiplicative Lipschitz Closure -/

/-- Exact integer-scaled Zonotope radius propagation for a 1-step morphism. -/
def zonoStepExact (L eps rho : Nat) : Nat :=
  L * rho + eps

/-- 3-stage heterogeneous chain: FWHT_TERNARY5 ∘ DUAL_CONSENSUS_Q4 ∘ KOOPMAN_JUMP. -/
theorem zono_heterogeneous_chain_closure
    (L₁ ε₁ L₂ ε₂ L₃ ε₃ ρ₀ : Nat) :
    zonoStepExact L₃ ε₃ (zonoStepExact L₂ ε₂ (zonoStepExact L₁ ε₁ ρ₀))
      = (L₃ * L₂ * L₁) * ρ₀ + (L₃ * L₂ * ε₁ + L₃ * ε₂ + ε₃) := by
  unfold zonoStepExact
  rw [Nat.mul_add, Nat.mul_add, Nat.mul_add]
  simp only [Nat.mul_assoc, Nat.add_assoc]

/-- Lax Monoidal Functor inequality: Q16.16 ceiling propagation soundly upper-bounds exact rational composition. -/
theorem lax_monoidal_q16_sound
    (L₁ ε₁ L₂ ε₂ ρ₀ : Nat) :
    L₂ * (L₁ * ρ₀ + ε₁ * Q16_SCALE) + ε₂ * Q16_SCALE * Q16_SCALE
      ≤ (q16MulCeil L₂ L₁ * ρ₀ + (q16MulCeil L₂ ε₁ + ε₂) * Q16_SCALE) * Q16_SCALE := by
  have h1 : L₂ * L₁ ≤ q16MulCeil L₂ L₁ * Q16_SCALE := q16MulCeil_sound L₂ L₁
  have h2 : L₂ * ε₁ ≤ q16MulCeil L₂ ε₁ * Q16_SCALE := q16MulCeil_sound L₂ ε₁
  have h1' : L₂ * L₁ * ρ₀ ≤ q16MulCeil L₂ L₁ * Q16_SCALE * ρ₀ := Nat.mul_le_mul_right ρ₀ h1
  have h2' : L₂ * ε₁ * Q16_SCALE ≤ q16MulCeil L₂ ε₁ * Q16_SCALE * Q16_SCALE :=
    Nat.mul_le_mul_right Q16_SCALE h2
  have hexpL : L₂ * (L₁ * ρ₀ + ε₁ * Q16_SCALE) = L₂ * L₁ * ρ₀ + L₂ * ε₁ * Q16_SCALE := by
    rw [Nat.mul_add, Nat.mul_assoc, Nat.mul_assoc]
  have hexpR :
      (q16MulCeil L₂ L₁ * ρ₀ + (q16MulCeil L₂ ε₁ + ε₂) * Q16_SCALE) * Q16_SCALE
        = q16MulCeil L₂ L₁ * Q16_SCALE * ρ₀
          + q16MulCeil L₂ ε₁ * Q16_SCALE * Q16_SCALE
          + ε₂ * Q16_SCALE * Q16_SCALE := by
    rw [Nat.add_mul, Nat.add_mul, Nat.add_mul]
    have hcomm : q16MulCeil L₂ L₁ * ρ₀ * Q16_SCALE = q16MulCeil L₂ L₁ * Q16_SCALE * ρ₀ := by
      rw [Nat.mul_assoc, Nat.mul_comm ρ₀ Q16_SCALE, ← Nat.mul_assoc]
    rw [hcomm, Nat.add_assoc]
  rw [hexpL, hexpR]
  omega

/-! ## 2. Non-Abelian Binary Icosahedral Group 2I & Profile-B 2I-Feistel Bijectivity -/

/-- Exact element of Q(√5) with denominator 4: represents (a + b√5) / 4. -/
structure QSqrt5 where
  a : Int
  b : Int
  deriving DecidableEq, Repr

/-- Exact unit quaternion over Q(√5)/4 representing an element of 2I (|2I| = 120). -/
structure Quat2I where
  w : QSqrt5
  x : QSqrt5
  y : QSqrt5
  z : QSqrt5
  deriving DecidableEq, Repr

/-- Abstract Group structure (non-abelian in general) for 2I-Feistel bijectivity proof. -/
structure FiniteGroup (G : Type) where
  mul       : G → G → G
  one       : G
  inv       : G → G
  mul_assoc : ∀ a b c : G, mul (mul a b) c = mul a (mul b c)
  one_mul   : ∀ a : G, mul one a = a
  mul_one   : ∀ a : G, mul a one = a
  mul_inv   : ∀ a : G, mul a (inv a) = one
  inv_mul   : ∀ a : G, mul (inv a) a = one

/-- Profile-B 2I-Feistel round forward map: (L, R) ↦ (R, L · F(R, K)). -/
def feistelForward {G K : Type} (grp : FiniteGroup G) (F : G → K → G) (k : K)
    (state : G × G) : G × G :=
  (state.2, grp.mul state.1 (F state.2 k))

/-- Profile-B 2I-Feistel round exact inverse map (right-inverse order for non-abelian G!):
    (L', R') ↦ (R' · F(L', K)⁻¹, L'). -/
def feistelInverse {G K : Type} (grp : FiniteGroup G) (F : G → K → G) (k : K)
    (state : G × G) : G × G :=
  (grp.mul state.2 (grp.inv (F state.1 k)), state.1)

/-- Exact left-inverse theorem for Profile-B 2I-Feistel across all states (L, R) ∈ G × G. -/
theorem feistel_left_inv {G K : Type} (grp : FiniteGroup G) (F : G → K → G) (k : K)
    (state : G × G) :
    feistelInverse grp F k (feistelForward grp F k state) = state := by
  rcases state with ⟨L, R⟩
  simp only [feistelForward, feistelInverse]
  rw [grp.mul_assoc, grp.mul_inv, grp.mul_one]

/-- Exact right-inverse theorem for Profile-B 2I-Feistel across all states (L, R) ∈ G × G. -/
theorem feistel_right_inv {G K : Type} (grp : FiniteGroup G) (F : G → K → G) (k : K)
    (state : G × G) :
    feistelForward grp F k (feistelInverse grp F k state) = state := by
  rcases state with ⟨L', R'⟩
  simp only [feistelForward, feistelInverse]
  rw [grp.mul_assoc, grp.inv_mul, grp.mul_one]

/-! ## 3. Genomic Splice & Recombination Algebra -/

/-! ### Theorem 3(a): Orthogonal Polyploid Superposition (⊕_H) Energy Conservation -/

/-- Exact energy of a sign-flipped Hadamard coordinate: (s * v)^2 = v^2 for s ∈ {-1, +1}. -/
theorem sign_energy_invariant (s v : Int) (hs : s = 1 ∨ s = -1) :
    (s * v) * (s * v) = v * v := by
  cases hs with
  | inl h => subst h; simp
  | inr h => subst h; simp [Int.neg_mul, Int.mul_neg]

/-- Antithetic pair energy conservation:
    (u + s*v)^2 + (u - s*v)^2 = 2 * (u^2 + v^2) for every s ∈ {-1, +1}.
    Averaging over s ∈ {-1, +1} gives exact E_s[(u + s*v)^2] = u^2 + v^2. -/
theorem polyploid_antithetic_energy_conservation (u v s : Int) (hs : s = 1 ∨ s = -1) :
    (u + s * v) * (u + s * v) + (u - s * v) * (u - s * v) = 2 * (u * u + v * v) := by
  cases hs with
  | inl h =>
    subst h
    simp only [Int.one_mul, Int.mul_add, Int.add_mul, Int.mul_sub, Int.sub_mul, Int.mul_comm v u]
    omega
  | inr h =>
    subst h
    simp only [Int.neg_mul, Int.one_mul, Int.mul_add, Int.add_mul, Int.mul_sub, Int.sub_mul,
               Int.mul_neg, Int.mul_comm v u]
    omega

/-! ### Theorem 3(b): Zero-Disruption Rank-Growth Grafting (▷_r) -/

/-- Zero-initialized Q16.16 LoRA graft output: W(x) + round_q16(B * (A * x)).
    At pre-step initialization B = 0, perturbation is identically 0 LSB. -/
def graftedForward (baseOut : Int) (B_zero_dot_Ax : Int) : Int :=
  baseOut + B_zero_dot_Ax

theorem rank_growth_graft_zero_disruption (baseOut : Int) (Ax : Int) :
    graftedForward baseOut (0 * Ax) = baseOut := by
  simp [graftedForward]

/-! ### Theorem 3(c): Sheaf H^1 Splice Admissibility Theorem -/

/-- Sheaf H^1 Splice Admissibility Theorem (Zero-Float Exact Integer Form):
    If 2 * (r_H1 + rho_zono) < delta_margin and s_i - s_j ≥ delta_margin,
    and both perturbed scores satisfy |s̃_k - s_k| ≤ r_H1 + rho_zono,
    then strict global Matryoshka retrieval ranking is preserved: s̃_i > s̃_j. -/
theorem sheaf_h1_splice_admissibility
    (s_i s_j s_tilde_i s_tilde_j r_H1 rho_zono delta_margin : Int)
    (h_margin : s_i - s_j ≥ delta_margin)
    (h_pert_i : s_i - (r_H1 + rho_zono) ≤ s_tilde_i)
    (h_pert_j : s_tilde_j ≤ s_j + (r_H1 + rho_zono))
    (h_admissible : 2 * (r_H1 + rho_zono) < delta_margin) :
    s_tilde_i > s_tilde_j := by
  omega

/-! ### Theorem 3(d): Disjoint-Support Polyploid Orthogonality & Zero Catastrophic Forgetting -/

/-- Pairwise disjoint support predicate for two integer adapter vectors. -/
def DisjointSupport : List Int → List Int → Prop
  | [], _ => True
  | _, [] => True
  | a :: as, b :: bs => (a = 0 ∨ b = 0) ∧ DisjointSupport as bs

/-- Theorem 3(d1): Disjoint-support polyploid domain deltas have exact dot product 0 (H^1 = 0). -/
theorem disjoint_support_dot_zero :
    ∀ (u v : List Int), DisjointSupport u v → groupDot u v = 0
  | [], _, _ => rfl
  | _ :: _, [], _ => rfl
  | a :: as, b :: bs, ⟨hab, hrest⟩ => by
    unfold groupDot
    have ih := disjoint_support_dot_zero as bs hrest
    rw [ih]
    cases hab with
    | inl ha => subst ha; simp
    | inr hb => subst hb; simp

/-- Elementwise residual addition for applying a domain adapter vector. -/
def vecAdd : List Int → List Int → List Int
  | [], _ => []
  | xs, [] => xs
  | x :: xs, d :: ds => (x + d) :: vecAdd xs ds

/-- Exact coordinate masking: a query supported on mask M sees 0 perturbation from any delta disjoint from M. -/
def maskedEval : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | m :: ms, x :: xs => m * x + maskedEval ms xs

/-- Theorem 3(d2): Zero Catastrophic Forgetting — grafting a new domain delta disjoint from
    a prior domain's query mask M yields 0 LSB drift on the prior domain's score. -/
theorem polyploid_zero_forgetting :
    ∀ (mask base delta : List Int),
      DisjointSupport mask delta →
      maskedEval mask (vecAdd base delta) = maskedEval mask base
  | [], _, _, _ => rfl
  | _ :: _, [], _, _ => by simp [vecAdd, maskedEval]
  | _ :: _, _ :: _, [], _ => by simp [vecAdd]
  | m :: ms, b :: bs, d :: ds, ⟨hmd, hrest⟩ => by
    simp only [vecAdd, maskedEval]
    have ih := polyploid_zero_forgetting ms bs ds hrest
    rw [ih]
    cases hmd with
    | inl hm => subst hm; simp
    | inr hd => subst hd; simp

end VLDGenomicAlgebra
