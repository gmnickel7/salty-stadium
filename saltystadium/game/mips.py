"""Tiny MIPS encoder for hook stubs (only what the hooks need)."""
REG = {n: i for i, n in enumerate(
    "zero at v0 v1 a0 a1 a2 a3 t0 t1 t2 t3 t4 t5 t6 t7 s0 s1 s2 s3 s4 s5 s6 s7 t8 t9 k0 k1 gp sp fp ra".split())}


def _i(op, rs, rt, imm):
    return (op << 26) | (REG[rs] << 21) | (REG[rt] << 16) | (imm & 0xFFFF)


def addiu(rt, rs, imm): return _i(9, rs, rt, imm)
def lui(rt, imm): return _i(15, "zero", rt, imm)
def lw(rt, off, base): return _i(0x23, base, rt, off)
def sw(rt, off, base): return _i(0x2B, base, rt, off)
def lbu(rt, off, base): return _i(0x24, base, rt, off)
def sb(rt, off, base): return _i(0x28, base, rt, off)
def li(rt, imm): return addiu(rt, "zero", imm)
def j(target): return (2 << 26) | ((target >> 2) & 0x3FFFFFF)
def jal(target): return (3 << 26) | ((target >> 2) & 0x3FFFFFF)
def jr(rs): return (REG[rs] << 21) | 8
NOP = 0


def hi_lo(addr):
    lo = addr & 0xFFFF
    return ((addr >> 16) + (1 if lo & 0x8000 else 0)) & 0xFFFF, lo
