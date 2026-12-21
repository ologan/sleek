// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Pure CPU symbolic expression bytecode (`SymOp`, `SymExprProgram`) and guard evaluator (`GuardOp`).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymOp {
    Const(i64),
    InputDim(usize),
    InputStride(usize),
    InputPtr(usize),
    InputScalarI64(usize),
    SlotPtr(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    FloorDiv(usize, usize),
    CeilDiv(usize, usize),
    Mod(usize, usize),
    Min(usize, usize),
    Max(usize, usize),
    AlignUp(usize, usize),
    Shl(usize, usize),
    Shr(usize, usize),
    BitAnd(usize, usize),
}

impl SymOp {
    pub fn from_tuple(op: u8, a: i64, b: i64) -> Result<Self, String> {
        let ua = || usize::try_from(a).map_err(|_| format!("negative SymOp operand a={a}"));
        let ub = || usize::try_from(b).map_err(|_| format!("negative SymOp operand b={b}"));
        match op {
            0 => Ok(SymOp::Const(a)),
            1 => Ok(SymOp::InputDim(ua()?)),
            2 => Ok(SymOp::InputStride(ua()?)),
            3 => Ok(SymOp::InputPtr(ua()?)),
            4 => Ok(SymOp::InputScalarI64(ua()?)),
            5 => Ok(SymOp::SlotPtr(ua()?)),
            10 => Ok(SymOp::Add(ua()?, ub()?)),
            11 => Ok(SymOp::Sub(ua()?, ub()?)),
            12 => Ok(SymOp::Mul(ua()?, ub()?)),
            13 => Ok(SymOp::FloorDiv(ua()?, ub()?)),
            14 => Ok(SymOp::CeilDiv(ua()?, ub()?)),
            15 => Ok(SymOp::Mod(ua()?, ub()?)),
            16 => Ok(SymOp::Min(ua()?, ub()?)),
            17 => Ok(SymOp::Max(ua()?, ub()?)),
            18 => Ok(SymOp::AlignUp(ua()?, ub()?)),
            19 => Ok(SymOp::Shl(ua()?, ub()?)),
            20 => Ok(SymOp::Shr(ua()?, ub()?)),
            21 => Ok(SymOp::BitAnd(ua()?, ub()?)),
            _ => Err(format!("unknown SymOp opcode {op}")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SymExprProgram {
    pub ops: Vec<SymOp>,
    /// Instructions `0..split_idx` depend only on inputs (used for guards & allocation sizes).
    /// Instructions `split_idx..ops.len()` may also read `SlotPtr` (allocated addresses).
    pub split_idx: usize,
}

impl SymExprProgram {
    pub fn validate(&self) -> Result<(), String> {
        if self.split_idx > self.ops.len() {
            return Err("SymExprProgram split_idx exceeds ops length".into());
        }
        for (i, &op) in self.ops.iter().enumerate() {
            let check_reg = |r: usize| -> Result<(), String> {
                if r >= i {
                    Err(format!("SymOp at {i} references non-earlier register {r}"))
                } else {
                    Ok(())
                }
            };
            match op {
                SymOp::SlotPtr(_) if i < self.split_idx => {
                    return Err(format!("SlotPtr at {i} appears before split_idx {}", self.split_idx));
                }
                SymOp::Add(a, b)
                | SymOp::Sub(a, b)
                | SymOp::Mul(a, b)
                | SymOp::FloorDiv(a, b)
                | SymOp::CeilDiv(a, b)
                | SymOp::Mod(a, b)
                | SymOp::Min(a, b)
                | SymOp::Max(a, b)
                | SymOp::AlignUp(a, b)
                | SymOp::Shl(a, b)
                | SymOp::Shr(a, b)
                | SymOp::BitAnd(a, b) => {
                    check_reg(a)?;
                    check_reg(b)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    #[inline]
    pub fn eval_range(
        &self,
        range: std::ops::Range<usize>,
        dims: &[i64],
        strides: &[i64],
        input_ptrs: &[u64],
        scalars_i64: &[i64],
        slot_ptrs: &[u64],
        regs: &mut [i64],
    ) -> Result<(), String> {
        for i in range {
            let v = match self.ops[i] {
                SymOp::Const(c) => c,
                SymOp::InputDim(idx) => *dims.get(idx).ok_or_else(|| format!("InputDim({idx}) out of range"))?,
                SymOp::InputStride(idx) => *strides
                    .get(idx)
                    .ok_or_else(|| format!("InputStride({idx}) out of range"))?,
                SymOp::InputPtr(idx) => *input_ptrs
                    .get(idx)
                    .ok_or_else(|| format!("InputPtr({idx}) out of range"))?
                    as i64,
                SymOp::InputScalarI64(idx) => *scalars_i64
                    .get(idx)
                    .ok_or_else(|| format!("InputScalarI64({idx}) out of range"))?,
                SymOp::SlotPtr(idx) => *slot_ptrs
                    .get(idx)
                    .ok_or_else(|| format!("SlotPtr({idx}) out of range"))?
                    as i64,
                SymOp::Add(a, b) => regs[a].wrapping_add(regs[b]),
                SymOp::Sub(a, b) => regs[a].wrapping_sub(regs[b]),
                SymOp::Mul(a, b) => regs[a].wrapping_mul(regs[b]),
                SymOp::FloorDiv(a, b) => {
                    let d = regs[b];
                    if d == 0 {
                        return Err("division by zero in SymExpr".into());
                    }
                    regs[a].div_euclid(d)
                }
                SymOp::CeilDiv(a, b) => {
                    let x = regs[a];
                    let d = regs[b];
                    if d <= 0 {
                        return Err("non-positive divisor in CeilDiv".into());
                    }
                    if x <= 0 { 0 } else { (x.saturating_add(d - 1)) / d }
                }
                SymOp::Mod(a, b) => {
                    let d = regs[b];
                    if d == 0 {
                        return Err("modulo by zero in SymExpr".into());
                    }
                    regs[a].rem_euclid(d)
                }
                SymOp::Min(a, b) => regs[a].min(regs[b]),
                SymOp::Max(a, b) => regs[a].max(regs[b]),
                SymOp::AlignUp(a, b) => {
                    let x = regs[a];
                    let al = regs[b];
                    if al <= 0 {
                        return Err("non-positive alignment in AlignUp".into());
                    }
                    if x <= 0 {
                        0
                    } else {
                        ((x.saturating_add(al - 1)) / al).saturating_mul(al)
                    }
                }
                SymOp::Shl(a, b) => regs[a].wrapping_shl(regs[b] as u32),
                SymOp::Shr(a, b) => regs[a].wrapping_shr(regs[b] as u32),
                SymOp::BitAnd(a, b) => regs[a] & regs[b],
            };
            regs[i] = v;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardOp {
    Eq(usize, usize),
    Ne(usize, usize),
    Lt(usize, usize),
    Le(usize, usize),
    Gt(usize, usize),
    Ge(usize, usize),
    DivisibleBy(usize, i64),
    PtrAligned(usize, u64),
    Int32Bounds(usize),
    PinnedPtrEq(usize, u64),
}

impl GuardOp {
    pub fn from_tuple(kind: u8, a: i64, b: i64, imm: i64) -> Result<Self, String> {
        let ua = || usize::try_from(a).map_err(|_| format!("negative GuardOp operand a={a}"));
        let ub = || usize::try_from(b).map_err(|_| format!("negative GuardOp operand b={b}"));
        match kind {
            0 => Ok(GuardOp::Eq(ua()?, ub()?)),
            1 => Ok(GuardOp::Ne(ua()?, ub()?)),
            2 => Ok(GuardOp::Lt(ua()?, ub()?)),
            3 => Ok(GuardOp::Le(ua()?, ub()?)),
            4 => Ok(GuardOp::Gt(ua()?, ub()?)),
            5 => Ok(GuardOp::Ge(ua()?, ub()?)),
            6 => Ok(GuardOp::DivisibleBy(ua()?, imm)),
            7 => Ok(GuardOp::PtrAligned(ua()?, imm as u64)),
            8 => Ok(GuardOp::Int32Bounds(ua()?)),
            9 => Ok(GuardOp::PinnedPtrEq(ua()?, imm as u64)),
            _ => Err(format!("unknown GuardOp kind {kind}")),
        }
    }

    #[inline]
    pub fn check(&self, regs: &[i64], input_ptrs: &[u64]) -> bool {
        match *self {
            GuardOp::Eq(a, b) => regs[a] == regs[b],
            GuardOp::Ne(a, b) => regs[a] != regs[b],
            GuardOp::Lt(a, b) => regs[a] < regs[b],
            GuardOp::Le(a, b) => regs[a] <= regs[b],
            GuardOp::Gt(a, b) => regs[a] > regs[b],
            GuardOp::Ge(a, b) => regs[a] >= regs[b],
            GuardOp::DivisibleBy(a, m) => m > 0 && (regs[a] % m == 0),
            GuardOp::PtrAligned(idx, align) => align > 0 && input_ptrs.get(idx).is_some_and(|&p| p % align == 0),
            GuardOp::Int32Bounds(a) => regs[a] >= i32::MIN as i64 && regs[a] <= i32::MAX as i64,
            GuardOp::PinnedPtrEq(idx, expected) => input_ptrs.get(idx).copied() == Some(expected),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sym_expr_and_guards_eval() {
        // Compute grid_x = ceil_div(dim0 * dim1, 256), bytes = align_up(dim0 * dim1 * 2, 512), ptr = slot0 + 1024
        let prog = SymExprProgram {
            ops: vec![
                SymOp::InputDim(0),   // r0 = M
                SymOp::InputDim(1),   // r1 = N
                SymOp::Mul(0, 1),     // r2 = M * N
                SymOp::Const(256),    // r3 = 256
                SymOp::CeilDiv(2, 3), // r4 = ceil_div(M * N, 256)
                SymOp::Const(2),      // r5 = 2
                SymOp::Mul(2, 5),     // r6 = M * N * 2
                SymOp::Const(512),    // r7 = 512
                SymOp::AlignUp(6, 7), // r8 = align_up(bytes, 512)
                // Phase B (split_idx = 9)
                SymOp::SlotPtr(0),  // r9 = slot0_base
                SymOp::Const(1024), // r10 = 1024
                SymOp::Add(9, 10),  // r11 = slot0_base + 1024
            ],
            split_idx: 9,
        };
        prog.validate().unwrap();
        let mut regs = vec![0i64; prog.ops.len()];
        let dims = [333i64, 128i64];
        let strides = [128i64, 1i64];
        let ptrs = [0x1000_0000u64];
        prog.eval_range(0..9, &dims, &strides, &ptrs, &[], &[0], &mut regs)
            .unwrap();
        assert_eq!(regs[2], 333 * 128);
        assert_eq!(regs[4], (333 * 128 + 255) / 256);
        assert_eq!(regs[8], ((333 * 128 * 2 + 511) / 512) * 512);

        let guards = [
            GuardOp::DivisibleBy(1, 16),
            GuardOp::PtrAligned(0, 32),
            GuardOp::Int32Bounds(2),
            GuardOp::PinnedPtrEq(0, 0x1000_0000),
        ];
        assert!(guards.iter().all(|g| g.check(&regs, &ptrs)));
        assert!(!GuardOp::PtrAligned(0, 64).check(&regs, &[0x1000_0020]));

        prog.eval_range(9..12, &dims, &strides, &ptrs, &[], &[0x2000_0000], &mut regs)
            .unwrap();
        assert_eq!(regs[11] as u64, 0x2000_0400);
    }

    #[test]
    fn sym_expr_rejects_slot_before_split() {
        let bad = SymExprProgram {
            ops: vec![SymOp::SlotPtr(0)],
            split_idx: 1,
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn sym_op_and_guard_op_reject_invalid_decoding_and_div_zero() {
        assert!(SymOp::from_tuple(255, 0, 0).is_err());
        assert!(SymOp::from_tuple(1, -1, 0).is_err());
        assert!(GuardOp::from_tuple(255, 0, 0, 0).is_err());
        assert!(GuardOp::from_tuple(0, -1, 0, 0).is_err());

        let div0 = SymExprProgram {
            ops: vec![SymOp::Const(10), SymOp::Const(0), SymOp::FloorDiv(0, 1)],
            split_idx: 3,
        };
        div0.validate().unwrap();
        let mut regs = [0i64; 3];
        assert!(div0.eval_range(0..3, &[], &[], &[], &[], &[], &mut regs).is_err());
    }
}
