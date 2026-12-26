//! Reconstruct adjacent `FastLanes` values and transpose small tiles in registers.

use core::arch::aarch64::vaddq_u32;
use core::arch::aarch64::vaddq_u64;
use core::arch::aarch64::vld1q_u32;
use core::arch::aarch64::vld1q_u64;
use core::arch::aarch64::vreinterpretq_u32_u64;
use core::arch::aarch64::vreinterpretq_u64_u32;
use core::arch::aarch64::vst1q_u32;
use core::arch::aarch64::vst1q_u64;
use core::arch::aarch64::vzip1q_u32;
use core::arch::aarch64::vzip1q_u64;
use core::arch::aarch64::vzip2q_u32;
use core::arch::aarch64::vzip2q_u64;
use core::mem::MaybeUninit;

use crate::{FL_ORDER, FastLanes};

/// # Safety
/// The caller must have established NEON support.
#[target_feature(enable = "neon")]
pub(super) unsafe fn undelta_untranspose<T: FastLanes, const LANES: usize>(
    deltas: &[T; 1024],
    bases: &[T; LANES],
    output: &mut [MaybeUninit<T>; 1024],
) {
    const {
        assert!(LANES == T::LANES);
    }
    // SAFETY: FastLanes is sealed to unsigned integers. Each vector spans adjacent lanes
    // in the same row. The FastLanes index of (row, lane) is
    // FL_ORDER[row / 8] * 16 + (row % 8) * 128 + lane. Each store writes consecutive
    // rows of a single lane, starting at its logical offset, exactly once. For 64-bit
    // values lane l starts at 64*l. For 32-bit values lanes 0..16 start there too,
    // and lanes 16..32 fill the second 32 values of each 64-value span.
    unsafe {
        if size_of::<T>() == 8 {
            let input = deltas.as_ptr().cast::<u64>();
            let out = output.as_mut_ptr().cast::<u64>();
            for first in [0, 8] {
                let mut values = core::array::from_fn::<_, 4, _>(|vector| {
                    vld1q_u64(bases.as_ptr().cast::<u64>().add(first + 2 * vector))
                });
                for (group, &fl) in FL_ORDER.iter().enumerate() {
                    for row in (0..8).step_by(2) {
                        let src = input.add(fl * 16 + first + row * 128);
                        for (vector, acc) in values.iter_mut().enumerate() {
                            let src = src.add(vector * 2);
                            let row0 = vaddq_u64(*acc, vld1q_u64(src));
                            let row1 = vaddq_u64(row0, vld1q_u64(src.add(128)));
                            *acc = row1;
                            let dest =
                                out.add(crate::transpose(first + 2 * vector) + group * 8 + row);
                            vst1q_u64(dest, vzip1q_u64(row0, row1));
                            vst1q_u64(dest.add(64), vzip2q_u64(row0, row1));
                        }
                    }
                }
            }
        } else {
            assert_eq!(size_of::<T>(), 4);
            let input = deltas.as_ptr().cast::<u32>();
            let out = output.as_mut_ptr().cast::<u32>();
            for first in [0, 16] {
                let mut values = core::array::from_fn::<_, 4, _>(|vector| {
                    vld1q_u32(bases.as_ptr().cast::<u32>().add(first + 4 * vector))
                });
                for (group, &fl) in FL_ORDER[..4].iter().enumerate() {
                    for row in [0, 4] {
                        let src = input.add(fl * 16 + first + row * 128);
                        for (vector, acc) in values.iter_mut().enumerate() {
                            let src = src.add(vector * 4);
                            let row0 = vaddq_u32(*acc, vld1q_u32(src));
                            let row1 = vaddq_u32(row0, vld1q_u32(src.add(128)));
                            let row2 = vaddq_u32(row1, vld1q_u32(src.add(256)));
                            let row3 = vaddq_u32(row2, vld1q_u32(src.add(384)));
                            *acc = row3;
                            let rows01_lo = vreinterpretq_u64_u32(vzip1q_u32(row0, row1));
                            let rows01_hi = vreinterpretq_u64_u32(vzip2q_u32(row0, row1));
                            let rows23_lo = vreinterpretq_u64_u32(vzip1q_u32(row2, row3));
                            let rows23_hi = vreinterpretq_u64_u32(vzip2q_u32(row2, row3));
                            let dest =
                                out.add(crate::transpose(first + 4 * vector) + group * 8 + row);
                            vst1q_u32(
                                dest,
                                vreinterpretq_u32_u64(vzip1q_u64(rows01_lo, rows23_lo)),
                            );
                            vst1q_u32(
                                dest.add(64),
                                vreinterpretq_u32_u64(vzip2q_u64(rows01_lo, rows23_lo)),
                            );
                            vst1q_u32(
                                dest.add(128),
                                vreinterpretq_u32_u64(vzip1q_u64(rows01_hi, rows23_hi)),
                            );
                            vst1q_u32(
                                dest.add(192),
                                vreinterpretq_u32_u64(vzip2q_u64(rows01_hi, rows23_hi)),
                            );
                        }
                    }
                }
            }
        }
    }
}
