use crate::{FastLanes, FastLanesComparable, supported_bit_width};
use crate::{unpack, width_dispatch};
use pastey::paste;

/// Compile-time geometry and bitmasks for SWAR comparisons within packed `FastLanes` words.
///
/// For `2 <= W <= T / 2`, each `T`-bit packed word holds `n >= 1` complete `W`-bit values from
/// one lane. Splitting those values into even and odd halves spaces them `2W` bits apart, leaving
/// `W >= 2` guard bits above every field so branchless broadword comparisons run on all fields in
/// parallel without cross-field carries or borrows.
mod swar {
    /// Precomputed geometry and SWAR masks for one packed word of a lane.
    #[derive(Clone, Copy)]
    pub(super) struct WordPlan {
        pub first_row: usize,
        pub start_bit: usize,
        pub n: usize,
        pub tail: usize,
        pub next_mask: u64,
        pub tail_shift: usize,
        pub straddle_row: usize,
        pub w_shift: usize,
        pub w_minus_1: usize,
        pub n_odd: usize,
        pub even_mask: u64,
        pub odd_mask: u64,
        pub high_e: u64,
        pub high_o: u64,
        pub one_e: u64,
        pub one_o: u64,
        pub shifts: [usize; 4],
        pub keeps: [u64; 4],
    }

    impl WordPlan {
        pub(super) const fn new(t_bits: usize, w_bits: usize, word: usize) -> Self {
            if w_bits < 2 || w_bits > t_bits / 2 || word >= w_bits {
                return Self {
                    first_row: 0,
                    start_bit: 0,
                    n: 0,
                    tail: 0,
                    next_mask: 0,
                    tail_shift: 0,
                    straddle_row: 0,
                    w_shift: 0,
                    w_minus_1: 0,
                    n_odd: 0,
                    even_mask: 0,
                    odd_mask: 0,
                    high_e: 0,
                    high_o: 0,
                    one_e: 0,
                    one_o: 0,
                    shifts: [0; 4],
                    keeps: [0; 4],
                };
            }

            let first_row = (word * t_bits).div_ceil(w_bits);
            let start_bit = first_row * w_bits - word * t_bits;
            let n = (t_bits - start_bit) / w_bits;
            let tail = t_bits - (start_bit + n * w_bits);
            let next_bits = if tail > 0 { w_bits - tail } else { 0 };
            let next_mask = if tail > 0 { (1u64 << next_bits) - 1 } else { 0 };
            let tail_shift = if tail > 0 { t_bits - tail } else { 0 };
            let straddle_row = if tail > 0 { first_row + n } else { 0 };

            let n_even = n.div_ceil(2);
            let n_odd = n / 2;

            let mut shifts = [0usize; 4];
            let mut keeps = [0u64; 4];
            let mut s = 0;
            while s < 4 {
                if (2usize << s) < n {
                    shifts[s] = (2 * (w_bits - 1)) << s;
                    keeps[s] = compress_keep_mask(w_bits, n, s);
                }
                s += 1;
            }

            Self {
                first_row,
                start_bit,
                n,
                tail,
                next_mask,
                tail_shift,
                straddle_row,
                w_shift: w_bits,
                w_minus_1: w_bits - 1,
                n_odd,
                even_mask: slot_mask(w_bits, n_even),
                odd_mask: slot_mask(w_bits, n_odd),
                high_e: slot_bits(w_bits, n_even, w_bits),
                high_o: slot_bits(w_bits, n_odd, w_bits),
                one_e: slot_bits(w_bits, n_even, 0),
                one_o: slot_bits(w_bits, n_odd, 0),
                shifts,
                keeps,
            }
        }
    }

    /// Mask with the low `w_bits` bits set in each of `count` slots spaced `2 * w_bits` apart.
    const fn slot_mask(w_bits: usize, count: usize) -> u64 {
        if w_bits < 2 || count == 0 {
            return 0;
        }
        let field = (1u64 << w_bits) - 1;
        let mut mask = 0u64;
        let mut i = 0;
        while i < count {
            mask |= field << (2 * i * w_bits);
            i += 1;
        }
        mask
    }

    /// Mask with bit `bit_offset` set in each of `count` slots spaced `2 * w_bits` apart.
    const fn slot_bits(w_bits: usize, count: usize, bit_offset: usize) -> u64 {
        if w_bits < 2 || count == 0 {
            return 0;
        }
        let mut mask = 0u64;
        let mut i = 0;
        while i < count {
            mask |= 1u64 << (2 * i * w_bits + bit_offset);
            i += 1;
        }
        mask
    }

    /// Keep-mask after compress stage `stage` for `n` fields of width `w_bits`.
    ///
    /// Before stage `s`, active bit groups of size `G = 2 << s` sit at stride `G * w_bits`.
    /// Stage `s` shifts by `G * (w_bits - 1)` to pack odd groups flush against even groups,
    /// producing `2G`-bit groups at stride `2G * w_bits`.
    const fn compress_keep_mask(w_bits: usize, n: usize, stage: usize) -> u64 {
        if w_bits < 2 || (2usize << stage) >= n {
            return 0;
        }
        let group_width = 4usize << stage;
        let mut mask = 0u64;
        let mut g = 0;
        while g * group_width < n {
            let rem = n - g * group_width;
            let bits = if rem < group_width { rem } else { group_width };
            let group_mask = (1u64 << bits) - 1;
            mask |= group_mask << (g * group_width * w_bits);
            g += 1;
        }
        mask
    }
}

/// Unrolls word indices `0..(T::T / 4)` for SWAR packing widths `W <= T / 4`.
macro_rules! seq_quarter_t {
    ($ident:ident in u8 $body:tt) => {
        seq_macro::seq!($ident in 0..2 $body);
    };
    ($ident:ident in u16 $body:tt) => {
        seq_macro::seq!($ident in 0..4 $body);
    };
    ($ident:ident in u32 $body:tt) => {
        seq_macro::seq!($ident in 0..8 $body);
    };
    ($ident:ident in u64 $body:tt) => {
        seq_macro::seq!($ident in 0..16 $body);
    };
}

trait SwarOp<T>: Copy {
    /// Evaluates the predicate in parallel across all active `2W`-bit slots in `v`.
    ///
    /// Returns a word whose bit `W` of each active slot is `1` iff that slot satisfies the
    /// predicate, and `0` everywhere else. Callers guarantee that the comparison constant(s) fit
    /// strictly within `W` bits.
    fn eval_swar(self, v: T, high: T, one: T) -> T;

    /// Evaluates the predicate on a single unpacked value.
    fn eval_scalar(self, v: T) -> bool;

    /// Evaluates the predicate on a `u8` element (only called when `W == 8 < T`, so constants fit).
    fn eval_u8(self, v: u8) -> bool;

    /// Evaluates the predicate on a `u16` element (only called when `W == 16 < T`, so constants fit).
    fn eval_u16(self, v: u16) -> bool;
}

/// Evaluates `pred` across 1024 contiguous elements of `Sub`, packing each 8 results LSB-first
/// into one byte of `mask`.
#[cfg(target_endian = "little")]
#[inline]
fn eval_subword_mask<Sub: Copy, F: Fn(Sub) -> bool>(sub_in: &[Sub; 1024], pred: F) -> [u8; 128] {
    // Compare all 1024 elements in a flat 1-D loop into uninitialized stack storage so LLVM emits
    // full-width contiguous SIMD loads and compares without a zero-init `memset`.
    let mut flags = [core::mem::MaybeUninit::<u8>::uninit(); 1024];
    for i in 0..1024 {
        flags[i].write(u8::from(pred(sub_in[i])));
    }
    // SAFETY: every element of `flags` was initialized in the loop above.
    let flags: &[u8; 1024] = unsafe { &*flags.as_ptr().cast::<[u8; 1024]>() };

    // Pack each 8 flag bytes (0 or 1) into 1 bitmask byte via a 64-bit magic multiply:
    // byte `k` (at bit `8*k`) multiplied by `1 << (56 - 7*k)` lands at bit `56 + k`.
    let mut mask = [0u8; 128];
    for g in 0..128 {
        let base = g * 8;
        let word = u64::from_le_bytes([
            flags[base],
            flags[base + 1],
            flags[base + 2],
            flags[base + 3],
            flags[base + 4],
            flags[base + 5],
            flags[base + 6],
            flags[base + 7],
        ]);
        mask[g] = (word.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
    }
    mask
}

#[derive(Clone, Copy)]
struct EqOp<T>(T);

#[derive(Clone, Copy)]
struct LtOp<T>(T);

#[derive(Clone, Copy)]
struct GtOp<T>(T);

#[derive(Clone, Copy)]
struct BetweenOp<T> {
    lower: T,
    upper: T,
}

/// A comparison for [`BitPackingCompare::unchecked_unpack_cmp_op`], against packed values of the
/// unsigned type `T`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp<T> {
    /// `value == T`.
    Eq(T),
    /// `value < T`.
    Lt(T),
    /// `value > T`.
    Gt(T),
    /// `lower <= value && value <= upper`. Always false when `lower > upper`.
    Between { lower: T, upper: T },
}

pub trait BitPackingCompare: FastLanes {
    /// A fused unpack (see `BitPacking::unpack`) and compare, packing the boolean results into a
    /// bitmask of `1024` bits (`16 x u64`).
    ///
    /// This compares, using the comparison function, all of the packed values against a constant
    /// `value`. The values are of type `Self`, whereas the comparison is on the type `V` (where
    /// `V::Bitpacked` = `Self`). This allows for comparison between signed values which are
    /// bit-packed as unsigned ones.
    ///
    /// The output is a bitmask in **lane-major order**, not logical row order. The `1024` bits
    /// are `Self::LANES` words of `Self::T` bits, one word per lane laid out contiguously
    /// (little-endian) in the `[u64; 16]`. Within a lane's word the comparison results are packed
    /// LSB-first: row `r` (for `r` in `0..Self::T`) lands at bit `r`, holding the comparison for
    /// the value at logical index `index(row, lane)` (see the `unpack!` macro). This is the
    /// cheapest order to produce: it needs no cross-lane shuffles, just a per-lane accumulator
    /// that the compiler keeps in a (vectorized) register.
    ///
    /// For `u64` this lane-major order is the bit-level [`crate::Transpose::untranspose`] of the
    /// logical mask. To recover logical row order (e.g. an Arrow-style boolean buffer), pass the
    /// result through [`crate::transpose_bits::<Self>`](crate::transpose_bits).
    fn unpack_cmp<const W: usize, const B: usize, V, F>(
        input: &[Self; B],
        output: &mut [u64; 16],
        comparison: F,
        value: V,
    ) where
        V: FastLanesComparable<Bitpacked = Self>,
        F: Fn(V, V) -> bool;

    /// A fused unpack (see `BitPacking::unpack`) and compare, packing the boolean results into a
    /// bitmask of `1024` bits (`16 x u64`). See [`BitPackingCompare::unpack_cmp`] for the output
    /// bit ordering.
    ///
    /// # Safety
    /// The input slice must be of length `1024 * W / T`, where `T` is the bit-width of Self and `W`
    /// is the packed width. The output is exactly `[u64; 16]` (`1024` bits).
    /// These lengths are checked only with `debug_assert` (i.e., not checked on release builds).
    ///
    /// # Panics
    /// Panics if `width` is greater than the bit-width of `Self`.
    unsafe fn unchecked_unpack_cmp<V, F>(
        width: usize,
        input: &[Self],
        output: &mut [u64; 16],
        comparison: F,
        value: V,
    ) where
        V: FastLanesComparable<Bitpacked = Self>,
        F: Fn(V, V) -> bool;

    /// [`BitPackingCompare::unchecked_unpack_cmp`] with one of a fixed set of comparisons, on
    /// the packed (unsigned) values. This crate compiles the kernel of each comparison at each
    /// width, so callers do not instantiate them: prefer this method when it can express the
    /// comparison. Signed values that are known to be non-negative compare the same as their
    /// packed values.
    ///
    /// # Safety
    /// The input slice must be of length `1024 * W / T`, where `T` is the bit-width of Self and `W`
    /// is the packed width. This length is checked only with `debug_assert`.
    ///
    /// # Panics
    /// Panics if `width` is greater than the bit-width of `Self`.
    unsafe fn unchecked_unpack_cmp_op(
        width: usize,
        input: &[Self],
        output: &mut [u64; 16],
        op: CmpOp<Self>,
    );
}

macro_rules! impl_packing_compare {
    ($T:ident) => {
        paste! {
            impl SwarOp<$T> for EqOp<$T> {
                #[inline(always)]
                fn eval_swar(self, v: $T, high: $T, one: $T) -> $T {
                    let c = one.wrapping_mul(self.0);
                    (!(((v ^ c) | high).wrapping_sub(one))) & high
                }

                #[inline(always)]
                fn eval_scalar(self, v: $T) -> bool {
                    v == self.0
                }

                #[inline(always)]
                fn eval_u8(self, v: u8) -> bool {
                    v == self.0 as u8
                }

                #[inline(always)]
                #[allow(clippy::cast_lossless)]
                fn eval_u16(self, v: u16) -> bool {
                    v == self.0 as u16
                }
            }

            impl SwarOp<$T> for LtOp<$T> {
                #[inline(always)]
                fn eval_swar(self, v: $T, high: $T, one: $T) -> $T {
                    let c = one.wrapping_mul(self.0);
                    (!((v | high).wrapping_sub(c))) & high
                }

                #[inline(always)]
                fn eval_scalar(self, v: $T) -> bool {
                    v < self.0
                }

                #[inline(always)]
                fn eval_u8(self, v: u8) -> bool {
                    v < self.0 as u8
                }

                #[inline(always)]
                #[allow(clippy::cast_lossless)]
                fn eval_u16(self, v: u16) -> bool {
                    v < self.0 as u16
                }
            }

            impl SwarOp<$T> for GtOp<$T> {
                #[inline(always)]
                fn eval_swar(self, v: $T, high: $T, one: $T) -> $T {
                    let c = one.wrapping_mul(self.0);
                    (!((c | high).wrapping_sub(v))) & high
                }

                #[inline(always)]
                fn eval_scalar(self, v: $T) -> bool {
                    v > self.0
                }

                #[inline(always)]
                fn eval_u8(self, v: u8) -> bool {
                    v > self.0 as u8
                }

                #[inline(always)]
                #[allow(clippy::cast_lossless)]
                fn eval_u16(self, v: u16) -> bool {
                    v > self.0 as u16
                }
            }

            impl SwarOp<$T> for BetweenOp<$T> {
                #[inline(always)]
                fn eval_swar(self, v: $T, high: $T, one: $T) -> $T {
                    let c_lo = one.wrapping_mul(self.lower);
                    let c_hi = one.wrapping_mul(self.upper);
                    ((v | high).wrapping_sub(c_lo) & (c_hi | high).wrapping_sub(v)) & high
                }

                #[inline(always)]
                fn eval_scalar(self, v: $T) -> bool {
                    v.wrapping_sub(self.lower) <= self.upper.wrapping_sub(self.lower)
                }

                #[inline(always)]
                fn eval_u8(self, v: u8) -> bool {
                    let lo = self.lower as u8;
                    let hi = self.upper as u8;
                    v.wrapping_sub(lo) <= hi.wrapping_sub(lo)
                }

                #[inline(always)]
                #[allow(clippy::cast_lossless)]
                fn eval_u16(self, v: u16) -> bool {
                    let lo = self.lower as u16;
                    let hi = self.upper as u16;
                    v.wrapping_sub(lo) <= hi.wrapping_sub(lo)
                }
            }

            /// Evaluates `op` in parallel across the `plan.n` contiguous `W`-bit values starting
            /// at bit 0 of `shifted`, returning their comparison bits packed in bits `0..plan.n`.
            #[inline(always)]
            fn [<swar_word_ $T>]<Op: SwarOp<$T>>(
                shifted: $T,
                plan: swar::WordPlan,
                op: Op,
            ) -> $T {
                let even = shifted & (plan.even_mask as $T);
                let even_hits = op.eval_swar(even, plan.high_e as $T, plan.one_e as $T);
                let mut bits = even_hits >> plan.w_shift;
                if plan.n_odd > 0 {
                    let odd = (shifted >> plan.w_shift) & (plan.odd_mask as $T);
                    let odd_hits = op.eval_swar(odd, plan.high_o as $T, plan.one_o as $T);
                    bits |= odd_hits >> plan.w_minus_1;
                }

                // Compress 2-bit pairs at stride `2 * W` into `0..plan.n`.
                // `plan.n <= 32` (at `T = 64, W = 2`), so at most 4 stages are needed.
                seq_macro::seq!(s in 0..4 {
                    if (2usize << s) < plan.n {
                        bits = (bits | (bits >> plan.shifts[s])) & (plan.keeps[s] as $T);
                    }
                });
                bits
            }

            /// # Safety
            /// `input` must hold `B == 1024 * W / T` elements, and `op`'s comparison constant(s)
            /// must fit within `W` bits when `W < T`.
            #[inline(always)]
            unsafe fn [<unpack_cmp_op_ $T>]<const W: usize, const B: usize, Op: SwarOp<$T>>(
                input: &[$T],
                output: &mut [u64; 16],
                op: Op,
            ) {
                const {
                    assert!(supported_bit_width(W, 8 * core::mem::size_of::<$T>()));
                    assert!(B == 1024 * W / <$T>::T);
                }
                // SAFETY: guaranteed by the caller.
                let input: &[$T; B] = unsafe { crate::as_array_unchecked(input) };
                // SAFETY: `[u64; 16]` and `[T; LANES]` are both 128 bytes and `u64` is at least
                // as aligned as `T`.
                let words: &mut [$T; <$T>::LANES] =
                    unsafe { &mut *output.as_mut_ptr().cast::<[$T; <$T>::LANES]>() };

                // At byte/halfword-aligned widths `W ∈ {8, 16}` with `W <= T / 4` (`u32` at W=8,
                // `u64` at W=8 and W=16), the packed buffer is already 1024 contiguous `u8`/`u16`
                // values on little-endian targets. Comparing them linearly lets LLVM emit
                // full-width `u8`/`u16` SIMD.
                #[cfg(target_endian = "little")]
                if (W == 8 || W == 16) && W <= <$T>::T / 4 {
                    let mask = if W == 8 {
                        // SAFETY: `W == 8` means `B * size_of::<T>() == 1024` bytes.
                        let sub = unsafe { &*input.as_ptr().cast::<[u8; 1024]>() };
                        eval_subword_mask(sub, |v| op.eval_u8(v))
                    } else {
                        // SAFETY: `W == 16 <= T / 4` implies `T == 64`, so `B * size_of::<T>() == 2048`
                        // bytes and `align_of::<T>() >= align_of::<u16>()`.
                        #[allow(clippy::cast_ptr_alignment)]
                        let sub = unsafe { &*input.as_ptr().cast::<[u16; 1024]>() };
                        eval_subword_mask(sub, |v| op.eval_u16(v))
                    };
                    let k = <$T>::T / W;
                    if k == 8 {
                        // `u64` at `W == 8`: each mask byte is already one byte of `words[lane]`.
                        let out_bytes: &mut [u8; 128] =
                            unsafe { &mut *output.as_mut_ptr().cast::<[u8; 128]>() };
                        for lane in 0..16 {
                            for w in 0..8 {
                                out_bytes[lane * 8 + w] = mask[w * 16 + lane];
                            }
                        }
                    } else {
                        // `k == 4` (`u32` at `W == 8`, `u64` at `W == 16`): each mask byte holds
                        // 4 bits for lane `2*p` (low nibble) and 4 bits for lane `2*p + 1`.
                        let pairs = <$T>::LANES / 2;
                        for p in 0..pairs {
                            let mut w0: $T = 0;
                            let mut w1: $T = 0;
                            for w in 0..W {
                                let m = mask[w * pairs + p];
                                w0 |= <$T>::from(m & 0x0F) << (4 * w);
                                w1 |= <$T>::from(m >> 4) << (4 * w);
                            }
                            words[2 * p] = w0;
                            words[2 * p + 1] = w1;
                        }
                    }
                    return;
                }

                // SWAR pays off when each packed word holds at least 4 elements (`W <= T / 4`),
                // amortizing the even/odd passes and bit-compression network.
                if W >= 2 && W <= <$T>::T / 4 {
                    for lane in 0..<$T>::LANES {
                        let mut out_word: $T = 0;
                        seq_quarter_t!(w in $T {
                            if w < W {
                                let plan = const { swar::WordPlan::new(<$T>::T, W, w) };
                                let curr = input[<$T>::LANES * w + lane];
                                let bits = [<swar_word_ $T>](curr >> plan.start_bit, plan, op);
                                out_word |= bits << plan.first_row;

                                if plan.tail > 0 {
                                    let next = input[<$T>::LANES * (w + 1) + lane];
                                    let straddle = (curr >> plan.tail_shift)
                                        | ((next & (plan.next_mask as $T)) << plan.tail);
                                    out_word |=
                                        <$T>::from(op.eval_scalar(straddle)) << plan.straddle_row;
                                }
                            }
                        });
                        words[lane] = out_word;
                    }
                } else {
                    for lane in 0..<$T>::LANES {
                        let mut word: $T = 0;
                        let mut bit: usize = 0;
                        unpack!($T, W, input, lane, |$idx, $elem| {
                            let _ = $idx;
                            word |= <$T>::from(op.eval_scalar($elem)) << bit;
                            #[allow(unused_assignments)]
                            { bit += 1; }
                        });
                        words[lane] = word;
                    }
                }
            }

            width_dispatch!(
                $T,
                [<unpack_cmp_op_width_ $T>],
                [<unpack_cmp_op_ $T>]<Op>(input: &[$T], output: &mut [u64; 16], op: Op)
                where
                    Op: SwarOp<$T>
            );

            /// # Safety
            /// `input` must hold `B == 1024 * W / T` elements.
            #[inline(always)]
            unsafe fn [<unpack_cmp_ $T>]<const W: usize, const B: usize, V, F>(
                input: &[$T],
                output: &mut [u64; 16],
                f: F,
                other: V,
            )
            where
                V: FastLanesComparable<Bitpacked = $T>,
                F: Fn(V, V) -> bool
            {
                const {
                    assert!(supported_bit_width(W, 8 * core::mem::size_of::<$T>()));
                    assert!(B == 1024 * W / <$T>::T);
                }
                // SAFETY: guaranteed by the caller.
                let input: &[$T; B] = unsafe { crate::as_array_unchecked(input) };

                // The output is 1024 bits laid out as `LANES` words of `T` bits each (which is
                // always 128 bytes == `[u64; 16]`). Each lane owns one contiguous word holding that
                // lane's `T` comparison results, LSB-first: row `r` lands at bit `r`. Per-lane
                // ownership means the accumulator stays in a register and the store is a single
                // contiguous (vectorizable) write per lane -- no `[bool; 1024]` (or `[T; 1024]`)
                // materialization, no cross-lane shuffles.
                //
                // For `u64` (`LANES == 16`) this LSB-first ordering coincides with the canonical
                // FastLanes transpose; for narrower widths it is the per-width packing that
                // [`crate::bit_transpose::untranspose_bits::<T>`] inverts. Either way that is what
                // [`untranspose_cmp_mask`] uses to recover logical row order.
                //
                // SAFETY: `[u64; 16]` and `[T; LANES]` are both exactly 128 bytes, and `u64`'s
                // alignment (8) is >= `T`'s alignment, so the reinterpret is sound.
                let words: &mut [$T; <$T>::LANES] =
                    unsafe { &mut *output.as_mut_ptr().cast::<[$T; <$T>::LANES]>() };

                for lane in 0..<$T>::LANES {
                    let mut word: $T = 0;
                    let mut bit: usize = 0;
                    unpack!($T, W, input, lane, |$idx, $elem| {
                        let _ = $idx;
                        word |= <$T>::from(f(V::as_unpacked($elem), other)) << bit;
                        #[allow(unused_assignments)]
                        { bit += 1; }
                    });
                    words[lane] = word;
                }
            }

            width_dispatch!(
                $T,
                [<unpack_cmp_width_ $T>],
                [<unpack_cmp_ $T>]<V, F>(input: &[$T], output: &mut [u64; 16], f: F, other: V)
                where
                    V: FastLanesComparable<Bitpacked = $T>,
                    F: Fn(V, V) -> bool
            );

            impl BitPackingCompare for $T {
                #[inline(never)]
                fn unpack_cmp<const W: usize, const B: usize, V, F>(
                    input: &[Self; B],
                    output: &mut [u64; 16],
                    f: F,
                    other: V,
                )
                where
                    V: FastLanesComparable<Bitpacked = Self>,
                    F: Fn(V, V) -> bool
                {
                    // SAFETY: the length of `input` is that of the array.
                    unsafe { [<unpack_cmp_ $T>]::<W, B, V, F>(input, output, f, other) }
                }

                unsafe fn unchecked_unpack_cmp<V, F>(
                     width: usize,
                     input: &[Self],
                     output: &mut [u64; 16],
                     comparison: F,
                     value: V,
                )
                where
                    V: FastLanesComparable<Bitpacked = Self>,
                    F: Fn(V, V) -> bool
                {
                    let packed_len = 128 * width / size_of::<Self>();
                    debug_assert_eq!(input.len(), packed_len, "Input buffer must be of size 1024 * W / T");
                    debug_assert!(width <= Self::T, "Width must be less than or equal to {}", Self::T);

                    // SAFETY: forwarded to the caller.
                    unsafe { [<unpack_cmp_width_ $T>]::dispatch(width, input, output, comparison, value) }
                }

                unsafe fn unchecked_unpack_cmp_op(
                    width: usize,
                    input: &[Self],
                    output: &mut [u64; 16],
                    op: CmpOp<Self>,
                ) {
                    let packed_len = 128 * width / size_of::<Self>();
                    debug_assert_eq!(input.len(), packed_len, "Input buffer must be of size 1024 * W / T");
                    debug_assert!(width <= Self::T, "Width must be less than or equal to {}", Self::T);

                    if width == 0 {
                        let matches = match op {
                            CmpOp::Eq(v) => v == 0,
                            CmpOp::Lt(v) => 0 < v,
                            CmpOp::Gt(_) => false,
                            CmpOp::Between { lower, upper } => lower == 0 && lower <= upper,
                        };
                        *output = if matches { [u64::MAX; 16] } else { [0; 16] };
                        return;
                    }

                    let max_packed: Self = if width == Self::T {
                        Self::MAX
                    } else {
                        (1 << width) - 1
                    };

                    // At `W == 1`, each bit of `input` is already a 1-bit packed value in the
                    // exact lane-major bitmask order of `output`.
                    let mut write_w1 = |invert: bool| {
                        // SAFETY: `width == 1` implies `input.len() == LANES`.
                        let src: &[$T; <$T>::LANES] = unsafe { crate::as_array_unchecked(input) };
                        // SAFETY: `[u64; 16]` and `[T; LANES]` are both 128 bytes and `u64` is at
                        // least as aligned as `T`.
                        let dst: &mut [$T; <$T>::LANES] =
                            unsafe { &mut *output.as_mut_ptr().cast::<[$T; <$T>::LANES]>() };
                        if invert {
                            for i in 0..<$T>::LANES {
                                dst[i] = !src[i];
                            }
                        } else {
                            dst.copy_from_slice(src);
                        }
                    };

                    // SAFETY: forwarded to the caller; every constant passed to dispatch fits
                    // within `width` bits.
                    unsafe {
                        match op {
                            CmpOp::Eq(value) => {
                                if value > max_packed {
                                    *output = [0; 16];
                                } else if width == 1 {
                                    write_w1(value == 0);
                                } else {
                                    [<unpack_cmp_op_width_ $T>]::dispatch(
                                        width,
                                        input,
                                        output,
                                        EqOp(value),
                                    );
                                }
                            }
                            CmpOp::Lt(value) => {
                                if value == 0 {
                                    *output = [0; 16];
                                } else if value > max_packed {
                                    *output = [u64::MAX; 16];
                                } else if width == 1 {
                                    write_w1(true);
                                } else {
                                    [<unpack_cmp_op_width_ $T>]::dispatch(
                                        width,
                                        input,
                                        output,
                                        LtOp(value),
                                    );
                                }
                            }
                            CmpOp::Gt(value) => {
                                if value >= max_packed {
                                    *output = [0; 16];
                                } else if width == 1 {
                                    write_w1(false);
                                } else {
                                    [<unpack_cmp_op_width_ $T>]::dispatch(
                                        width,
                                        input,
                                        output,
                                        GtOp(value),
                                    );
                                }
                            }
                            CmpOp::Between { lower, upper } => {
                                if lower > upper || lower > max_packed {
                                    *output = [0; 16];
                                } else {
                                    let upper = upper.min(max_packed);
                                    if lower == 0 && upper == max_packed {
                                        *output = [u64::MAX; 16];
                                    } else if width == 1 {
                                        write_w1(lower == 0);
                                    } else {
                                        [<unpack_cmp_op_width_ $T>]::dispatch(
                                            width,
                                            input,
                                            output,
                                            BetweenOp { lower, upper },
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };
}

impl_packing_compare!(u8);
impl_packing_compare!(u16);
impl_packing_compare!(u32);
impl_packing_compare!(u64);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BitPacking, transpose_bits};
    use alloc::{format, string::ToString, vec};
    use core::array;
    use core::fmt::Debug;
    use hegel::TestCase;
    use hegel::generators as gs;
    use hegel::generators::Integer;
    use pastey::paste;

    /// Reference bitmask in the same `FastLanes` (LSB-first, per-lane) order produced by
    /// `unpack_cmp`:
    /// fully unpack, then for each lane set bit `row` from the comparison of the value at the
    /// logical index `index(row, lane)`.
    fn reference_mask<T, V, F>(packed_unpacked: &[T; 1024], f: F, other: V) -> [u64; 16]
    where
        T: FastLanes,
        V: FastLanesComparable<Bitpacked = T>,
        F: Fn(V, V) -> bool,
    {
        let mut out = [0u64; 16];
        for lane in 0..T::LANES {
            for row in 0..T::T {
                // `index(row, lane)` from the unpack macro.
                let o = row / 8;
                let s = row % 8;
                let idx = (crate::FL_ORDER[o] * 16) + (s * 128) + lane;
                if f(V::as_unpacked(packed_unpacked[idx]), other) {
                    // LSB-first within each lane word: row `r` lands at bit `r`.
                    let bit = lane * T::T + row;
                    out[bit / 64] |= 1u64 << (bit % 64);
                }
            }
        }
        out
    }

    fn comparison<V: PartialOrd>(operation: u8) -> fn(V, V) -> bool {
        match operation {
            0 => |a, b| a == b,
            1 => |a, b| a != b,
            2 => |a, b| a < b,
            3 => |a, b| a <= b,
            4 => |a, b| a > b,
            5 => |a, b| a >= b,
            _ => unreachable!("unsupported comparison {operation}"),
        }
    }

    #[test]
    fn test_unpack_eq() {
        type T = u32;
        const W: usize = 10;
        const B: usize = 1024 * W / T::T;

        let values = array::from_fn(|i| i as T % (1 << W));

        let mut packed = [0; (128 * W) / size_of::<T>()];
        T::pack::<W, B>(&values, &mut packed);

        let mut unpacked = [0u32; 1024];
        T::unpack::<W, B>(&packed, &mut unpacked);

        // Check equality against every value of the vector.
        for v in 0..1024 {
            let cmp = {
                let mut output = [0u64; 16];
                T::unpack_cmp::<W, B, _, _>(&packed, &mut output, |a, b| a == b, v);
                output
            };

            let expected = reference_mask(&unpacked, |a, b| a == b, v);
            assert_eq!(cmp, expected, "Failed == {v}");
        }
    }

    fn assert_unpack_cmp_matches_reference<T, V>(tc: &TestCase)
    where
        T: BitPacking + BitPackingCompare + Debug + Integer + Send + Sync + 'static,
        V: Debug + FastLanesComparable<Bitpacked = T> + Integer + PartialOrd + 'static,
    {
        let values: [T; 1024] = tc.draw(gs::arrays(gs::integers::<T>()));
        let other = tc.draw(gs::integers::<V>());

        for width in 0..=T::T {
            let packed_len = 1024 * width / T::T;
            let mut packed = vec![T::max_value(); packed_len];
            unsafe { T::unchecked_pack(width, &values, &mut packed) };
            let mask = if width == 0 {
                T::zero()
            } else if width == T::T {
                T::max_value()
            } else {
                (T::one() << width) - T::one()
            };
            let unpacked = values.map(|value| value & mask);

            for operation in 0..=5 {
                let f = comparison::<V>(operation);
                let expected = reference_mask(&unpacked, f, other);
                let mut actual = [u64::MAX; 16];
                unsafe {
                    T::unchecked_unpack_cmp(width, &packed, &mut actual, f, other);
                }

                assert_eq!(
                    actual,
                    expected,
                    "bitpacked={} comparable={} width={width} operation={operation}",
                    core::any::type_name::<T>(),
                    core::any::type_name::<V>(),
                );
            }
        }
    }

    fn assert_unpack_cmp_transposes_to_logical<T, V>(tc: &TestCase)
    where
        T: BitPacking + BitPackingCompare + Debug + Integer + Send + Sync + 'static,
        V: Debug + FastLanesComparable<Bitpacked = T> + Integer + PartialOrd + 'static,
    {
        let values: [T; 1024] = tc.draw(gs::arrays(gs::integers::<T>()));
        let other = tc.draw(gs::integers::<V>());

        for width in 0..=T::T {
            let packed_len = 1024 * width / T::T;
            let mut packed = vec![T::max_value(); packed_len];
            unsafe { T::unchecked_pack(width, &values, &mut packed) };
            let mask = if width == 0 {
                T::zero()
            } else if width == T::T {
                T::max_value()
            } else {
                (T::one() << width) - T::one()
            };
            let unpacked = values.map(|value| value & mask);

            for operation in 0..=5 {
                let f = comparison::<V>(operation);
                let mut expected = [0u64; 16];
                for (index, value) in unpacked.iter().copied().enumerate() {
                    if f(V::as_unpacked(value), other) {
                        expected[index / 64] |= 1u64 << (index % 64);
                    }
                }

                let mut lane_major = [u64::MAX; 16];
                unsafe {
                    T::unchecked_unpack_cmp(width, &packed, &mut lane_major, f, other);
                }
                let mut actual = [u64::MAX; 16];
                transpose_bits::<T>(&lane_major, &mut actual);

                assert_eq!(
                    actual,
                    expected,
                    "bitpacked={} comparable={} width={width} operation={operation}",
                    core::any::type_name::<T>(),
                    core::any::type_name::<V>(),
                );
            }
        }
    }

    /// `reference(value, a, b)` for a [`CmpOp`] built from `a` and `b`.
    type Reference<T> = fn(T, T, T) -> bool;

    fn assert_unpack_cmp_op_matches_reference<T>(tc: &TestCase)
    where
        T: BitPacking
            + BitPackingCompare
            + FastLanesComparable<Bitpacked = T>
            + Debug
            + Integer
            + Send
            + Sync
            + num_traits::WrappingSub
            + 'static,
    {
        let values: [T; 1024] = tc.draw(gs::arrays(gs::integers::<T>()));
        let a = tc.draw(gs::integers::<T>());
        let b = tc.draw(gs::integers::<T>());

        for width in 0..=T::T {
            let packed_len = 1024 * width / T::T;
            let mut packed = vec![T::max_value(); packed_len];
            unsafe { T::unchecked_pack(width, &values, &mut packed) };
            let mask = if width == 0 {
                T::zero()
            } else if width == T::T {
                T::max_value()
            } else {
                (T::one() << width) - T::one()
            };
            let unpacked = values.map(|value| value & mask);

            let cases: [(CmpOp<T>, Reference<T>); 4] = [
                (CmpOp::Eq(a), |v, a, _| v == a),
                (CmpOp::Lt(a), |v, a, _| v < a),
                (CmpOp::Gt(a), |v, a, _| v > a),
                (CmpOp::Between { lower: a, upper: b }, |v, a, b| {
                    a <= v && v <= b
                }),
            ];
            for (op, f) in cases {
                let expected = reference_mask(&unpacked, |v: T, _| f(v, a, b), a);
                let mut actual = [u64::MAX; 16];
                unsafe { T::unchecked_unpack_cmp_op(width, &packed, &mut actual, op) };
                assert_eq!(actual, expected, "width={width} op={op:?}");
            }
        }
    }

    macro_rules! cmp_op_property_tests {
        ($T:ident) => {
            paste! {
                #[hegel::test(test_cases = 10)]
                fn [<test_unpack_cmp_op_matches_reference_ $T>](tc: TestCase) {
                    assert_unpack_cmp_op_matches_reference::<$T>(&tc);
                }
            }
        };
    }

    cmp_op_property_tests!(u8);
    cmp_op_property_tests!(u16);
    cmp_op_property_tests!(u32);
    cmp_op_property_tests!(u64);

    /// Deterministic coverage of in-range and boundary constants for every width `0..=T`, since
    /// uniform random `u64` constants rarely land inside `[0, 2^W - 1]` for narrow widths.
    fn assert_unpack_cmp_op_boundaries<T>()
    where
        T: BitPacking
            + BitPackingCompare
            + FastLanesComparable<Bitpacked = T>
            + Debug
            + num_traits::FromPrimitive
            + 'static,
    {
        let values: [T; 1024] = array::from_fn(|i| {
            // Mix low bits, high bits, and powers of two across all lanes and rows.
            let mixed = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i as u64);
            let truncated = if T::T == 64 {
                mixed
            } else {
                mixed & ((1u64 << T::T) - 1)
            };
            T::from_u64(truncated).unwrap_or_else(T::zero)
        });

        for width in 0..=T::T {
            let packed_len = 1024 * width / T::T;
            let mut packed = vec![T::max_value(); packed_len];
            unsafe { T::unchecked_pack(width, &values, &mut packed) };
            let mask = if width == 0 {
                T::zero()
            } else if width == T::T {
                T::max_value()
            } else {
                (T::one() << width) - T::one()
            };
            let unpacked = values.map(|value| value & mask);

            let one = T::one();
            let mid = mask >> 1;
            let mut edge_values = vec![T::zero(), one, mid, mask, T::max_value()];
            if mask > T::zero() {
                edge_values.push(mask - one);
            }
            if mask < T::max_value() {
                edge_values.push(mask + one);
            }

            for &a in &edge_values {
                for (op, f) in [
                    (CmpOp::Eq(a), (|v, c| v == c) as fn(T, T) -> bool),
                    (CmpOp::Lt(a), |v, c| v < c),
                    (CmpOp::Gt(a), |v, c| v > c),
                ] {
                    let expected = reference_mask(&unpacked, f, a);
                    let mut actual = [u64::MAX; 16];
                    unsafe { T::unchecked_unpack_cmp_op(width, &packed, &mut actual, op) };
                    assert_eq!(actual, expected, "width={width} op={op:?}");
                }

                for &b in &edge_values {
                    let op = CmpOp::Between { lower: a, upper: b };
                    let expected = reference_mask(&unpacked, |v: T, _| a <= v && v <= b, a);
                    let mut actual = [u64::MAX; 16];
                    unsafe { T::unchecked_unpack_cmp_op(width, &packed, &mut actual, op) };
                    assert_eq!(actual, expected, "width={width} op={op:?}");
                }
            }
        }
    }

    #[test]
    fn test_unpack_cmp_op_boundaries_all_types() {
        assert_unpack_cmp_op_boundaries::<u8>();
        assert_unpack_cmp_op_boundaries::<u16>();
        assert_unpack_cmp_op_boundaries::<u32>();
        assert_unpack_cmp_op_boundaries::<u64>();
    }

    macro_rules! comparison_property_tests {
        ($T:ident, $V:ident) => {
            paste! {
                #[hegel::test(test_cases = 10)]
                fn [<test_unpack_cmp_matches_reference_ $T _ $V>](tc: TestCase) {
                    assert_unpack_cmp_matches_reference::<$T, $V>(&tc);
                }

                #[hegel::test(test_cases = 10)]
                fn [<test_unpack_cmp_transposes_to_logical_ $T _ $V>](tc: TestCase) {
                    assert_unpack_cmp_transposes_to_logical::<$T, $V>(&tc);
                }
            }
        };
    }

    comparison_property_tests!(u8, u8);
    comparison_property_tests!(u8, i8);
    comparison_property_tests!(u16, u16);
    comparison_property_tests!(u16, i16);
    comparison_property_tests!(u32, u32);
    comparison_property_tests!(u32, i32);
    comparison_property_tests!(u64, u64);
    comparison_property_tests!(u64, i64);
}
