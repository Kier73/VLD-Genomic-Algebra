;; ============================================================================
;; VLD Genomic-Algebra Wave 2 — Standalone Zero-Import WebAssembly Module (.wat)
;; Core Kernel: FWHT-256 + 5-Trit/Byte Branchless Ternary GEMV
;; 100% Zero-Float Purity: Strictly i32 instructions (0 f32/f64 opcodes)
;; ============================================================================
(module
  ;; Export 1 page (64 KiB) of linear memory; zero host imports
  (memory (export "memory") 1)

  ;; Helper: clamp i32 v to [-4096, 4096]
  (func $clamp4096 (param $v i32) (result i32)
    (if (i32.lt_s (local.get $v) (i32.const -4096))
      (then (return (i32.const -4096))))
    (if (i32.gt_s (local.get $v) (i32.const 4096))
      (then (return (i32.const 4096))))
    (local.get $v)
  )

  ;; Exported: in-place integer FWHT-256 at byte offset $ptr (256 x i32 = 1024 bytes)
  (func (export "fwht256") (param $ptr i32)
    (local $len i32)
    (local $step i32)
    (local $i i32)
    (local $j i32)
    (local $addr_a i32)
    (local $addr_b i32)
    (local $a i32)
    (local $b i32)

    (local.set $len (i32.const 1))
    (block $break_len
      (loop $loop_len
        (br_if $break_len (i32.ge_s (local.get $len) (i32.const 256)))
        (local.set $step (i32.shl (local.get $len) (i32.const 1)))
        (local.set $i (i32.const 0))
        (block $break_i
          (loop $loop_i
            (br_if $break_i (i32.ge_s (local.get $i) (i32.const 256)))
            (local.set $j (i32.const 0))
            (block $break_j
              (loop $loop_j
                (br_if $break_j (i32.ge_s (local.get $j) (local.get $len)))
                (local.set $addr_a
                  (i32.add (local.get $ptr)
                    (i32.shl (i32.add (local.get $i) (local.get $j)) (i32.const 2))))
                (local.set $addr_b
                  (i32.add (local.get $addr_a)
                    (i32.shl (local.get $len) (i32.const 2))))
                (local.set $a (i32.load (local.get $addr_a)))
                (local.set $b (i32.load (local.get $addr_b)))
                (i32.store (local.get $addr_a) (i32.add (local.get $a) (local.get $b)))
                (i32.store (local.get $addr_b) (i32.sub (local.get $a) (local.get $b)))
                (local.set $j (i32.add (local.get $j) (i32.const 1)))
                (br $loop_j)
              )
            )
            (local.set $i (i32.add (local.get $i) (local.get $step)))
            (br $loop_i)
          )
        )
        (local.set $len (i32.shl (local.get $len) (i32.const 1)))
        (br $loop_len)
      )
    )

    ;; Normalize >> 4 and clamp to [-4096, 4096]
    (local.set $i (i32.const 0))
    (block $break_norm
      (loop $loop_norm
        (br_if $break_norm (i32.ge_s (local.get $i) (i32.const 256)))
        (local.set $addr_a (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2))))
        (i32.store
          (local.get $addr_a)
          (call $clamp4096 (i32.shr_s (i32.load (local.get $addr_a)) (i32.const 4))))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $loop_norm)
      )
    )
  )

  ;; Exported: Branchless 5-trit/byte Ternary GEMV
  ;; y[r] = clamp((sum_k trit(r,k) * x[k]) >> shift, -4096, 4096)
  (func (export "trit5_gemv")
    (param $w_ptr i32) (param $x_ptr i32) (param $y_ptr i32)
    (param $rows i32)  (param $cols i32)  (param $stride i32) (param $shift i32)
    (local $r i32) (local $b i32) (local $k i32) (local $t i32)
    (local $v i32) (local $trit i32) (local $acc i32)
    (local $row_base i32) (local $xval i32) (local $is_nz i32) (local $mask i32)

    (local.set $r (i32.const 0))
    (block $break_r
      (loop $loop_r
        (br_if $break_r (i32.ge_s (local.get $r) (local.get $rows)))
        (local.set $row_base (i32.add (local.get $w_ptr) (i32.mul (local.get $r) (local.get $stride))))
        (local.set $acc (i32.const 0))
        (local.set $k (i32.const 0))
        (local.set $b (i32.const 0))
        (block $break_b
          (loop $loop_b
            (br_if $break_b (i32.ge_s (local.get $b) (local.get $stride)))
            (local.set $v (i32.load8_u (i32.add (local.get $row_base) (local.get $b))))
            (local.set $t (i32.const 0))
            (block $break_t
              (loop $loop_t
                (br_if $break_t (i32.ge_s (local.get $t) (i32.const 5)))
                (br_if $break_t (i32.ge_s (local.get $k) (local.get $cols)))
                ;; trit = (v % 3) - 1; v = v / 3
                (local.set $trit (i32.sub (i32.rem_u (local.get $v) (i32.const 3)) (i32.const 1)))
                (local.set $v (i32.div_u (local.get $v) (i32.const 3)))
                ;; Branchless sign-mask accumulate: ((x & is_nz) ^ mask) - mask
                (local.set $xval (i32.load (i32.add (local.get $x_ptr) (i32.shl (local.get $k) (i32.const 2)))))
                (local.set $is_nz (i32.sub (i32.const 0) (i32.and (local.get $trit) (i32.const 1))))
                (local.set $mask (i32.shr_s (local.get $trit) (i32.const 31)))
                (local.set $acc
                  (i32.add (local.get $acc)
                    (i32.sub
                      (i32.xor (i32.and (local.get $xval) (local.get $is_nz)) (local.get $mask))
                      (local.get $mask))))
                (local.set $k (i32.add (local.get $k) (i32.const 1)))
                (local.set $t (i32.add (local.get $t) (i32.const 1)))
                (br $loop_t)
              )
            )
            (local.set $b (i32.add (local.get $b) (i32.const 1)))
            (br $loop_b)
          )
        )
        (i32.store
          (i32.add (local.get $y_ptr) (i32.shl (local.get $r) (i32.const 2)))
          (call $clamp4096 (i32.shr_s (local.get $acc) (local.get $shift))))
        (local.set $r (i32.add (local.get $r) (i32.const 1)))
        (br $loop_r)
      )
    )
  )
)
