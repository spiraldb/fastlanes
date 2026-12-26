#![allow(unexpected_cfgs)]

fn main() {
    divan::main();
}

mod bench {
    use divan::Bencher;
    use fastlanes::{
        BitPacking, BitPackingCompare, CmpOp, FastLanes, FastLanesComparable, transpose_bits,
    };
    use num_traits::FromPrimitive;
    use std::hint::black_box;

    const ALL_WIDTHS: [usize; 63] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    ];

    /// Full drop-in for `cmp_seq`: fused compare into a transposed mask, then bit-untranspose into
    /// logical row order. Identical output to unpack-then-`collect_bool`.
    #[divan::bench(types=[u8, u16, u32, u64], args=ALL_WIDTHS, sample_count = 2000)]
    fn cmp_fused<T>(bencher: Bencher, width: usize)
    where
        T: BitPacking
            + BitPackingCompare
            + FastLanes
            + FastLanesComparable<Bitpacked = T>
            + FromPrimitive
            + Copy,
    {
        if width >= T::T {
            return;
        }
        let value = T::from_usize(1).expect("");
        let values = [T::from_usize(2).expect(""); 1024];
        let mut packed = vec![T::zero(); 128 * width / size_of::<T>()];
        unsafe { T::unchecked_pack(width, &values, &mut packed) };

        let mut transposed = [0u64; 16];
        let mut logical = [0u64; 16];

        bencher.bench_local(|| {
            unsafe {
                T::unchecked_unpack_cmp(
                    black_box(width),
                    black_box(&packed),
                    &mut transposed,
                    |a, b| a == b,
                    black_box(value),
                );
            }
            transpose_bits::<T>(black_box(&transposed), &mut logical);
            black_box(&logical);
        });
    }

    /// Representative widths covering `W == 1`, straddling and aligned SWAR (`W = 3, 4`),
    /// sub-word SIMD (`W = 8, 16`), and the `W > T / 4` fallback (`W = 32`).
    const CMP_OP_WIDTHS: [usize; 6] = [1, 3, 4, 8, 16, 32];

    /// Precompiled `CmpOp` fused compare + bit-transpose (the entry point Vortex uses).
    #[divan::bench(types=[u8, u16, u32, u64], args=CMP_OP_WIDTHS, sample_count = 2000)]
    fn cmp_op_lt<T>(bencher: Bencher, width: usize)
    where
        T: BitPacking + BitPackingCompare + FastLanes + FromPrimitive + Copy,
    {
        if width >= T::T {
            return;
        }
        let value = T::from_usize(1).expect("");
        let values = [T::from_usize(2).expect(""); 1024];
        let mut packed = vec![T::zero(); 128 * width / size_of::<T>()];
        unsafe { T::unchecked_pack(width, &values, &mut packed) };

        let mut transposed = [0u64; 16];
        let mut logical = [0u64; 16];

        bencher.bench_local(|| {
            unsafe {
                T::unchecked_unpack_cmp_op(
                    black_box(width),
                    black_box(&packed),
                    &mut transposed,
                    black_box(CmpOp::Lt(value)),
                );
            }
            transpose_bits::<T>(black_box(&transposed), &mut logical);
            black_box(&logical);
        });
    }
}
