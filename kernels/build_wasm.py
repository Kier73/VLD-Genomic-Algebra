#!/usr/bin/env python3
"""
Assembles the exact Zero-Import WebAssembly binary (vld_core_fwht_ternary.wasm)
matching vld_core_fwht_ternary.wat (FWHT-256 + 5-trit/byte branchless ternary GEMV),
and audits every emitted opcode to verify 0 floating-point WASM instructions.
"""
import os

# WASM value types
I32 = 0x7F
VOID = 0x40

# WASM opcodes (strictly control + memory i32 + i32 arithmetic)
OP_BLOCK     = 0x02
OP_LOOP      = 0x03
OP_IF        = 0x04
OP_END       = 0x0B
OP_BR        = 0x0C
OP_BR_IF     = 0x0D
OP_RETURN    = 0x0F
OP_CALL      = 0x10
OP_LOCAL_GET = 0x20
OP_LOCAL_SET = 0x21
OP_I32_LOAD    = 0x28
OP_I32_LOAD8_U = 0x2D
OP_I32_STORE   = 0x36
OP_I32_CONST = 0x41
OP_I32_LT_S  = 0x48
OP_I32_GT_S  = 0x4A
OP_I32_GE_S  = 0x4E
OP_I32_ADD   = 0x6A
OP_I32_SUB   = 0x6B
OP_I32_MUL   = 0x6C
OP_I32_DIV_U = 0x6E
OP_I32_REM_U = 0x70
OP_I32_AND   = 0x71
OP_I32_XOR   = 0x73
OP_I32_SHL   = 0x74
OP_I32_SHR_S = 0x75

# Forbidden float opcodes for audit
FLOAT_OPCODES = (
    set(range(0x2A, 0x2C)) |  # f32.load, f64.load
    set(range(0x38, 0x3A)) |  # f32.store, f64.store
    set(range(0x43, 0x45)) |  # f32.const, f64.const
    set(range(0x5B, 0x67)) |  # f32/f64 relops
    set(range(0x8B, 0xA7)) |  # f32/f64 arithmetic
    set(range(0xA8, 0xC0))    # f32/f64 conversions/reinterprets
)

def uleb128(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val != 0:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)

def sleb128(val: int) -> bytes:
    out = bytearray()
    more = True
    while more:
        b = val & 0x7F
        val >>= 7
        if (val == 0 and (b & 0x40) == 0) or (val == -1 and (b & 0x40) != 0):
            more = False
        else:
            b |= 0x80
        out.append(b)
    return bytes(out)

def vec(items) -> bytes:
    return uleb128(len(items)) + b"".join(items)

def section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + uleb128(len(payload)) + payload

def i32_const(v: int) -> bytes:
    return bytes([OP_I32_CONST]) + sleb128(v)

def local_get(idx: int) -> bytes:
    return bytes([OP_LOCAL_GET]) + uleb128(idx)

def local_set(idx: int) -> bytes:
    return bytes([OP_LOCAL_SET]) + uleb128(idx)

def i32_load(align=2, offset=0) -> bytes:
    return bytes([OP_I32_LOAD]) + uleb128(align) + uleb128(offset)

def i32_load8_u(align=0, offset=0) -> bytes:
    return bytes([OP_I32_LOAD8_U]) + uleb128(align) + uleb128(offset)

def i32_store(align=2, offset=0) -> bytes:
    return bytes([OP_I32_STORE]) + uleb128(align) + uleb128(offset)

def encode_func_body(n_i32_locals: int, expr: bytes) -> bytes:
    locals_vec = vec([uleb128(n_i32_locals) + bytes([I32])]) if n_i32_locals > 0 else b"\x00"
    body = locals_vec + expr + bytes([OP_END])
    return uleb128(len(body)) + body

def build_clamp4096_body() -> tuple[bytes, list[int]]:
    ops = []
    code = bytearray()
    def emit(op, extra=b""):
        ops.append(op)
        code.append(op)
        code.extend(extra)

    # if v < -4096: return -4096
    emit(OP_LOCAL_GET, uleb128(0))
    emit(OP_I32_CONST, sleb128(-4096))
    emit(OP_I32_LT_S)
    emit(OP_IF, bytes([VOID]))
    emit(OP_I32_CONST, sleb128(-4096))
    emit(OP_RETURN)
    emit(OP_END)
    # if v > 4096: return 4096
    emit(OP_LOCAL_GET, uleb128(0))
    emit(OP_I32_CONST, sleb128(4096))
    emit(OP_I32_GT_S)
    emit(OP_IF, bytes([VOID]))
    emit(OP_I32_CONST, sleb128(4096))
    emit(OP_RETURN)
    emit(OP_END)
    # return v
    emit(OP_LOCAL_GET, uleb128(0))
    return encode_func_body(0, bytes(code)), ops

def build_fwht256_body() -> tuple[bytes, list[int]]:
    # params: 0=ptr
    # locals: 1=len, 2=step, 3=i, 4=j, 5=addr_a, 6=addr_b, 7=a, 8=b
    PTR, LEN, STEP, I, J, ADDR_A, ADDR_B, A, B = range(9)
    ops = []
    code = bytearray()
    def emit(op, extra=b""):
        ops.append(op)
        code.append(op)
        code.extend(extra)

    # len = 1
    emit(OP_I32_CONST, sleb128(1))
    emit(OP_LOCAL_SET, uleb128(LEN))
    emit(OP_BLOCK, bytes([VOID]))          # $break_len
    emit(OP_LOOP, bytes([VOID]))           # $loop_len
    emit(OP_LOCAL_GET, uleb128(LEN))
    emit(OP_I32_CONST, sleb128(256))
    emit(OP_I32_GE_S)
    emit(OP_BR_IF, uleb128(1))             # br_if $break_len

    # step = len << 1
    emit(OP_LOCAL_GET, uleb128(LEN))
    emit(OP_I32_CONST, sleb128(1))
    emit(OP_I32_SHL)
    emit(OP_LOCAL_SET, uleb128(STEP))

    # i = 0
    emit(OP_I32_CONST, sleb128(0))
    emit(OP_LOCAL_SET, uleb128(I))
    emit(OP_BLOCK, bytes([VOID]))          # $break_i
    emit(OP_LOOP, bytes([VOID]))           # $loop_i
    emit(OP_LOCAL_GET, uleb128(I))
    emit(OP_I32_CONST, sleb128(256))
    emit(OP_I32_GE_S)
    emit(OP_BR_IF, uleb128(1))             # br_if $break_i

    # j = 0
    emit(OP_I32_CONST, sleb128(0))
    emit(OP_LOCAL_SET, uleb128(J))
    emit(OP_BLOCK, bytes([VOID]))          # $break_j
    emit(OP_LOOP, bytes([VOID]))           # $loop_j
    emit(OP_LOCAL_GET, uleb128(J))
    emit(OP_LOCAL_GET, uleb128(LEN))
    emit(OP_I32_GE_S)
    emit(OP_BR_IF, uleb128(1))             # br_if $break_j

    # addr_a = ptr + ((i + j) << 2)
    emit(OP_LOCAL_GET, uleb128(PTR))
    emit(OP_LOCAL_GET, uleb128(I))
    emit(OP_LOCAL_GET, uleb128(J))
    emit(OP_I32_ADD)
    emit(OP_I32_CONST, sleb128(2))
    emit(OP_I32_SHL)
    emit(OP_I32_ADD)
    emit(OP_LOCAL_SET, uleb128(ADDR_A))

    # addr_b = addr_a + (len << 2)
    emit(OP_LOCAL_GET, uleb128(ADDR_A))
    emit(OP_LOCAL_GET, uleb128(LEN))
    emit(OP_I32_CONST, sleb128(2))
    emit(OP_I32_SHL)
    emit(OP_I32_ADD)
    emit(OP_LOCAL_SET, uleb128(ADDR_B))

    # a = load(addr_a); b = load(addr_b)
    emit(OP_LOCAL_GET, uleb128(ADDR_A))
    emit(OP_I32_LOAD, uleb128(2) + uleb128(0))
    emit(OP_LOCAL_SET, uleb128(A))
    emit(OP_LOCAL_GET, uleb128(ADDR_B))
    emit(OP_I32_LOAD, uleb128(2) + uleb128(0))
    emit(OP_LOCAL_SET, uleb128(B))

    # store(addr_a, a + b); store(addr_b, a - b)
    emit(OP_LOCAL_GET, uleb128(ADDR_A))
    emit(OP_LOCAL_GET, uleb128(A))
    emit(OP_LOCAL_GET, uleb128(B))
    emit(OP_I32_ADD)
    emit(OP_I32_STORE, uleb128(2) + uleb128(0))

    emit(OP_LOCAL_GET, uleb128(ADDR_B))
    emit(OP_LOCAL_GET, uleb128(A))
    emit(OP_LOCAL_GET, uleb128(B))
    emit(OP_I32_SUB)
    emit(OP_I32_STORE, uleb128(2) + uleb128(0))

    # j += 1
    emit(OP_LOCAL_GET, uleb128(J))
    emit(OP_I32_CONST, sleb128(1))
    emit(OP_I32_ADD)
    emit(OP_LOCAL_SET, uleb128(J))
    emit(OP_BR, uleb128(0))
    emit(OP_END)                           # end $loop_j
    emit(OP_END)                           # end $break_j

    # i += step
    emit(OP_LOCAL_GET, uleb128(I))
    emit(OP_LOCAL_GET, uleb128(STEP))
    emit(OP_I32_ADD)
    emit(OP_LOCAL_SET, uleb128(I))
    emit(OP_BR, uleb128(0))
    emit(OP_END)                           # end $loop_i
    emit(OP_END)                           # end $break_i

    # len <<= 1
    emit(OP_LOCAL_GET, uleb128(LEN))
    emit(OP_I32_CONST, sleb128(1))
    emit(OP_I32_SHL)
    emit(OP_LOCAL_SET, uleb128(LEN))
    emit(OP_BR, uleb128(0))
    emit(OP_END)                           # end $loop_len
    emit(OP_END)                           # end $break_len

    # Normalize >> 4 and clamp4096
    emit(OP_I32_CONST, sleb128(0))
    emit(OP_LOCAL_SET, uleb128(I))
    emit(OP_BLOCK, bytes([VOID]))
    emit(OP_LOOP, bytes([VOID]))
    emit(OP_LOCAL_GET, uleb128(I))
    emit(OP_I32_CONST, sleb128(256))
    emit(OP_I32_GE_S)
    emit(OP_BR_IF, uleb128(1))

    emit(OP_LOCAL_GET, uleb128(PTR))
    emit(OP_LOCAL_GET, uleb128(I))
    emit(OP_I32_CONST, sleb128(2))
    emit(OP_I32_SHL)
    emit(OP_I32_ADD)
    emit(OP_LOCAL_SET, uleb128(ADDR_A))

    emit(OP_LOCAL_GET, uleb128(ADDR_A))
    emit(OP_LOCAL_GET, uleb128(ADDR_A))
    emit(OP_I32_LOAD, uleb128(2) + uleb128(0))
    emit(OP_I32_CONST, sleb128(4))
    emit(OP_I32_SHR_S)
    emit(OP_CALL, uleb128(0))              # call $clamp4096
    emit(OP_I32_STORE, uleb128(2) + uleb128(0))

    emit(OP_LOCAL_GET, uleb128(I))
    emit(OP_I32_CONST, sleb128(1))
    emit(OP_I32_ADD)
    emit(OP_LOCAL_SET, uleb128(I))
    emit(OP_BR, uleb128(0))
    emit(OP_END)
    emit(OP_END)

    return encode_func_body(8, bytes(code)), ops

def build_trit5_gemv_body() -> tuple[bytes, list[int]]:
    # params: 0=w_ptr, 1=x_ptr, 2=y_ptr, 3=rows, 4=cols, 5=stride, 6=shift
    # locals: 7=r, 8=b, 9=k, 10=t, 11=v, 12=trit, 13=acc, 14=row_base, 15=xval, 16=is_nz, 17=mask
    W_PTR, X_PTR, Y_PTR, ROWS, COLS, STRIDE, SHIFT = range(7)
    R, B, K, T, V, TRIT, ACC, ROW_BASE, XVAL, IS_NZ, MASK = range(7, 18)
    ops = []
    code = bytearray()
    def emit(op, extra=b""):
        ops.append(op)
        code.append(op)
        code.extend(extra)

    # r = 0
    emit(OP_I32_CONST, sleb128(0))
    emit(OP_LOCAL_SET, uleb128(R))
    emit(OP_BLOCK, bytes([VOID]))          # $break_r
    emit(OP_LOOP, bytes([VOID]))           # $loop_r
    emit(OP_LOCAL_GET, uleb128(R))
    emit(OP_LOCAL_GET, uleb128(ROWS))
    emit(OP_I32_GE_S)
    emit(OP_BR_IF, uleb128(1))

    # row_base = w_ptr + r * stride
    emit(OP_LOCAL_GET, uleb128(W_PTR))
    emit(OP_LOCAL_GET, uleb128(R))
    emit(OP_LOCAL_GET, uleb128(STRIDE))
    emit(OP_I32_MUL)
    emit(OP_I32_ADD)
    emit(OP_LOCAL_SET, uleb128(ROW_BASE))

    # acc = 0; k = 0; b = 0
    emit(OP_I32_CONST, sleb128(0))
    emit(OP_LOCAL_SET, uleb128(ACC))
    emit(OP_I32_CONST, sleb128(0))
    emit(OP_LOCAL_SET, uleb128(K))
    emit(OP_I32_CONST, sleb128(0))
    emit(OP_LOCAL_SET, uleb128(B))

    emit(OP_BLOCK, bytes([VOID]))          # $break_b
    emit(OP_LOOP, bytes([VOID]))           # $loop_b
    emit(OP_LOCAL_GET, uleb128(B))
    emit(OP_LOCAL_GET, uleb128(STRIDE))
    emit(OP_I32_GE_S)
    emit(OP_BR_IF, uleb128(1))

    # v = load8_u(row_base + b)
    emit(OP_LOCAL_GET, uleb128(ROW_BASE))
    emit(OP_LOCAL_GET, uleb128(B))
    emit(OP_I32_ADD)
    emit(OP_I32_LOAD8_U, uleb128(0) + uleb128(0))
    emit(OP_LOCAL_SET, uleb128(V))

    # t = 0
    emit(OP_I32_CONST, sleb128(0))
    emit(OP_LOCAL_SET, uleb128(T))
    emit(OP_BLOCK, bytes([VOID]))          # $break_t
    emit(OP_LOOP, bytes([VOID]))           # $loop_t
    emit(OP_LOCAL_GET, uleb128(T))
    emit(OP_I32_CONST, sleb128(5))
    emit(OP_I32_GE_S)
    emit(OP_BR_IF, uleb128(1))
    emit(OP_LOCAL_GET, uleb128(K))
    emit(OP_LOCAL_GET, uleb128(COLS))
    emit(OP_I32_GE_S)
    emit(OP_BR_IF, uleb128(1))

    # trit = (v % 3) - 1; v = v / 3
    emit(OP_LOCAL_GET, uleb128(V))
    emit(OP_I32_CONST, sleb128(3))
    emit(OP_I32_REM_U)
    emit(OP_I32_CONST, sleb128(1))
    emit(OP_I32_SUB)
    emit(OP_LOCAL_SET, uleb128(TRIT))

    emit(OP_LOCAL_GET, uleb128(V))
    emit(OP_I32_CONST, sleb128(3))
    emit(OP_I32_DIV_U)
    emit(OP_LOCAL_SET, uleb128(V))

    # xval = load(x_ptr + (k << 2))
    emit(OP_LOCAL_GET, uleb128(X_PTR))
    emit(OP_LOCAL_GET, uleb128(K))
    emit(OP_I32_CONST, sleb128(2))
    emit(OP_I32_SHL)
    emit(OP_I32_ADD)
    emit(OP_I32_LOAD, uleb128(2) + uleb128(0))
    emit(OP_LOCAL_SET, uleb128(XVAL))

    # is_nz = 0 - (trit & 1)
    emit(OP_I32_CONST, sleb128(0))
    emit(OP_LOCAL_GET, uleb128(TRIT))
    emit(OP_I32_CONST, sleb128(1))
    emit(OP_I32_AND)
    emit(OP_I32_SUB)
    emit(OP_LOCAL_SET, uleb128(IS_NZ))

    # mask = trit >> 31
    emit(OP_LOCAL_GET, uleb128(TRIT))
    emit(OP_I32_CONST, sleb128(31))
    emit(OP_I32_SHR_S)
    emit(OP_LOCAL_SET, uleb128(MASK))

    # acc += ((xval & is_nz) ^ mask) - mask
    emit(OP_LOCAL_GET, uleb128(ACC))
    emit(OP_LOCAL_GET, uleb128(XVAL))
    emit(OP_LOCAL_GET, uleb128(IS_NZ))
    emit(OP_I32_AND)
    emit(OP_LOCAL_GET, uleb128(MASK))
    emit(OP_I32_XOR)
    emit(OP_LOCAL_GET, uleb128(MASK))
    emit(OP_I32_SUB)
    emit(OP_I32_ADD)
    emit(OP_LOCAL_SET, uleb128(ACC))

    # k += 1; t += 1
    emit(OP_LOCAL_GET, uleb128(K))
    emit(OP_I32_CONST, sleb128(1))
    emit(OP_I32_ADD)
    emit(OP_LOCAL_SET, uleb128(K))

    emit(OP_LOCAL_GET, uleb128(T))
    emit(OP_I32_CONST, sleb128(1))
    emit(OP_I32_ADD)
    emit(OP_LOCAL_SET, uleb128(T))
    emit(OP_BR, uleb128(0))
    emit(OP_END)                           # end $loop_t
    emit(OP_END)                           # end $break_t

    # b += 1
    emit(OP_LOCAL_GET, uleb128(B))
    emit(OP_I32_CONST, sleb128(1))
    emit(OP_I32_ADD)
    emit(OP_LOCAL_SET, uleb128(B))
    emit(OP_BR, uleb128(0))
    emit(OP_END)                           # end $loop_b
    emit(OP_END)                           # end $break_b

    # store(y_ptr + (r << 2), clamp4096(acc >> shift))
    emit(OP_LOCAL_GET, uleb128(Y_PTR))
    emit(OP_LOCAL_GET, uleb128(R))
    emit(OP_I32_CONST, sleb128(2))
    emit(OP_I32_SHL)
    emit(OP_I32_ADD)
    emit(OP_LOCAL_GET, uleb128(ACC))
    emit(OP_LOCAL_GET, uleb128(SHIFT))
    emit(OP_I32_SHR_S)
    emit(OP_CALL, uleb128(0))
    emit(OP_I32_STORE, uleb128(2) + uleb128(0))

    # r += 1
    emit(OP_LOCAL_GET, uleb128(R))
    emit(OP_I32_CONST, sleb128(1))
    emit(OP_I32_ADD)
    emit(OP_LOCAL_SET, uleb128(R))
    emit(OP_BR, uleb128(0))
    emit(OP_END)                           # end $loop_r
    emit(OP_END)                           # end $break_r

    return encode_func_body(11, bytes(code)), ops

def build_wasm():
    # Type section (id=1):
    # type 0: (i32) -> (i32)           [$clamp4096]
    # type 1: (i32) -> ()              [fwht256]
    # type 2: (i32*7) -> ()            [trit5_gemv]
    t0 = b"\x60" + vec([bytes([I32])]) + vec([bytes([I32])])
    t1 = b"\x60" + vec([bytes([I32])]) + vec([])
    t2 = b"\x60" + vec([bytes([I32])] * 7) + vec([])
    sec_type = section(1, vec([t0, t1, t2]))

    # Function section (id=3): funcs 0, 1, 2 -> types 0, 1, 2
    sec_func = section(3, vec([uleb128(0), uleb128(1), uleb128(2)]))

    # Memory section (id=5): 1 page min (64 KiB)
    sec_mem = section(5, vec([b"\x00" + uleb128(1)]))

    # Export section (id=7): memory, fwht256, trit5_gemv
    def exp(name: str, kind: int, idx: int) -> bytes:
        nb = name.encode("utf-8")
        return uleb128(len(nb)) + nb + bytes([kind]) + uleb128(idx)

    sec_export = section(7, vec([
        exp("memory", 0x02, 0),
        exp("fwht256", 0x00, 1),
        exp("trit5_gemv", 0x00, 2),
    ]))

    # Code section (id=10)
    b0, ops0 = build_clamp4096_body()
    b1, ops1 = build_fwht256_body()
    b2, ops2 = build_trit5_gemv_body()
    sec_code = section(10, vec([b0, b1, b2]))

    wasm = b"\x00asm\x01\x00\x00\x00" + sec_type + sec_func + sec_mem + sec_export + sec_code

    all_ops = ops0 + ops1 + ops2
    fp_ops = [op for op in all_ops if op in FLOAT_OPCODES]
    assert len(fp_ops) == 0, f"Found forbidden float opcodes: {fp_ops}"

    out_path = "/tmp/vld_wave2_fast/vld_core_fwht_ternary.wasm"
    with open(out_path, "wb") as f:
        f.write(wasm)

    print(f"Wrote {out_path} ({len(wasm)} bytes, {len(all_ops)} total opcodes, {len(fp_ops)} FP opcodes, 0 imports)")

if __name__ == "__main__":
    build_wasm()
