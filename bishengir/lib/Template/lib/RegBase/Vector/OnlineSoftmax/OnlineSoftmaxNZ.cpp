/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// FP32 NZ16 scores -> FP8 NZ32 probabilities, FP32 max and block sum.
// Adapted from fa_aiv.cce: reduce across N1, broadcast per row, then
// cast/Or/Gather. Running l and alpha are updated by the caller.
#define TILING_KEY_VAR

#include "kernel_operator.h"
#include "Utils.h"
#include <stdint.h>
using namespace AscendC;
using namespace AscendC::Reg;

// P is in [0,1] for finite rows. Preserve NaNs like the Triton FP8 cast;
// the reference CCE's SAT mode maps these NaNs to zero on this device.
constexpr CastTrait cast0 = {RegLayout::ZERO, SatMode::NO_SAT,
                             MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait cast1 = {RegLayout::ONE, SatMode::NO_SAT,
                             MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

#define PARAMS                                                                 \
  memref_t<__ubuf__ float, 4> *scores, memref_t<__ubuf__ float, 1> *old_m,     \
      memref_t<__ubuf__ uint8_t, 1> *pack_index,                               \
      memref_t<__ubuf__ float8_e4m3_t, 4> *p,                                  \
      memref_t<__ubuf__ float, 1> *new_m,                                      \
      memref_t<__ubuf__ float, 1> *block_sum

extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_online_softmax_nz_f32_f8e4m3fn(PARAMS) {
  auto s = scores->aligned + scores->offset;
  auto mi = old_m->aligned + old_m->offset;
  auto po = p->aligned + p->offset;
  auto mo = new_m->aligned + new_m->offset;
  auto so = block_sum->aligned + block_sum->offset;
  auto lut = pack_index->aligned + pack_index->offset;
  const uint16_t rows = scores->sizes[1] * 16;
  const uint16_t blocks = scores->sizes[0];
  const uint32_t sn = scores->strides[0], sm = scores->strides[1];
  const uint32_t pn = p->strides[0], pm = p->strides[1];
  __VEC_SCOPE__ {
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t count = 128;
    MaskReg half_bytes = UpdateMask<uint8_t>(count);
    RegTensor<uint32_t> lane, row, even, odd, oldidx, selectidx, three;
    Arange((RegTensor<int32_t> &)lane, int32_t(0));
    ShiftRights(row, lane, int16_t(4), all);
    ShiftLefts(even, row, int16_t(1), all);
    Adds(odd, even, uint32_t(1), all);
    Duplicate(three, uint32_t(3), all);
    And(selectidx, lane, three, all);
    ShiftLefts(selectidx, selectidx, int16_t(4), all);
    RegTensor<uint8_t> indices;
    LoadAlign(indices, lut);
    UnalignRegForStore um, us;
    RegTensor<float> mgroup, prevm, x, xmax, mn;
    RegTensor<float> e0, e1, sum, tmp0, tmp1, packed_state;
    RegTensor<float8_e4m3_t> f0, f1;
    RegTensor<uint8_t> joined, reordered;
    for (uint16_t r = 0; r < rows; r += 8) {
      // Eight state values -> eight groups of eight lanes (no overread).
      LoadAlign<float, LoadDist::DIST_E2B_B32>(mgroup, mi + r);
      for (uint16_t half = 0; half < 2; ++half) {
        const uint16_t rr = r + half * 4;
        const uint32_t soff = (rr / 16) * sm + (rr % 16) * 16;
        const uint32_t pof = (rr / 16) * pm + (rr % 16) * 32;
        ShiftLefts(oldidx, row, int16_t(3), all);
        Adds(oldidx, oldidx, uint32_t(half * 32), all);
        Gather(prevm, mgroup, oldidx);
        LoadAlign(xmax, s + soff); // four rows x 16 columns, still NZ
        for (uint16_t j = 1; j < blocks; ++j) {
          LoadAlign(x, s + j * sn + soff);
          Max(xmax, xmax, x, all);
        }
        // FP32 data blocks have 8 lanes: combine two halves of each 16-col row.
        ReduceDataBlock<ReduceType::MAX>(xmax, xmax, all);
        Gather(tmp0, xmax, even);
        Gather(tmp1, xmax, odd);
        Max(mn, tmp0, tmp1, all);
        Max(mn, mn, prevm, all);
        Duplicate(sum, 0.0f, all);
        for (uint16_t j = 0; j < blocks; j += 2) {
          LoadAlign(e0, s + j * sn + soff);
          LoadAlign(e1, s + (j + 1) * sn + soff);
          Sub(e0, e0, mn, all);
          Sub(e1, e1, mn, all);
          Exp(e0, e0, all);
          Exp(e1, e1, all);
          Add(sum, sum, e0, all);
          Add(sum, sum, e1, all);
          Cast<float8_e4m3_t, float, cast0>(f0, e0, all);
          Cast<float8_e4m3_t, float, cast1>(f1, e1, all);
          Or(joined, (RegTensor<uint8_t> &)f0, (RegTensor<uint8_t> &)f1, bytes);
          Gather(reordered, joined, indices);
          if (blocks == 32) {
            // N512: P byte strides are [128*rows, 1024, 64, 1].
            // Max has consumed all 512 columns of these four rows, and
            // e0/e1 are already loaded before overwriting score block j.
            // Each P row occupies only the first 32 bytes of its 64-byte
            // score row; never overwrite the following, unread rows.
            const uint32_t pof512 = (rr / 16) * pm + (rr % 16) * 64;
            // CANN dav_3510 supports b8 vsstb: stride is in 32-byte blocks.
            StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(
                (__ubuf__ uint8_t *)po + (j / 2) * pn + pof512, reordered,
                uint32_t(2), half_bytes);
          } else {
            StoreAlign((__ubuf__ uint8_t *)po + (j / 2) * pn + pof, reordered,
                       half_bytes); // four rows x 32 FP8 columns
          }
        }
        ReduceDataBlock<ReduceType::SUM>(sum, sum, all);
        Gather(tmp0, sum, even);
        Gather(tmp1, sum, odd);
        Add(sum, tmp0, tmp1, all);
        Gather(packed_state, mn, selectidx);
        StoreUnAlign(mo, packed_state, um, 4);
        Gather(packed_state, sum, selectidx);
        StoreUnAlign(so, packed_state, us, 4);
      }
    }
    StoreUnAlignPost(mo, um, 0);
    StoreUnAlignPost(so, us, 0);
  }
}

// N512 FP16 ABI: half score/max in UB, FP32 exp/sum only in registers.
// P_offset(k,r,c) = 64*rows*k + 512*(r/16) + 32*(r%16) + c.
// Each pair of NZ16 blocks is loaded before P overwrites its even block.
constexpr CastTrait f16Cast2 = {RegLayout::TWO, SatMode::NO_SAT,
                               MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait f16Cast3 = {RegLayout::THREE, SatMode::NO_SAT,
                               MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_online_softmax_nz_f16_f8e4m3fn(
    memref_t<__ubuf__ half, 4> *scores,
    memref_t<__ubuf__ half, 1> *old_m,
    memref_t<__ubuf__ uint8_t, 1> *pack_index,
    memref_t<__ubuf__ float8_e4m3_t, 4> *p,
    memref_t<__ubuf__ half, 1> *new_m,
    memref_t<__ubuf__ float, 1> *block_sum) {
  auto s = scores->aligned + scores->offset;
  auto mi = old_m->aligned + old_m->offset;
  auto po = (__ubuf__ uint8_t *)(p->aligned + p->offset);
  auto mo = new_m->aligned + new_m->offset;
  auto so = block_sum->aligned + block_sum->offset;
  auto lut = pack_index->aligned + pack_index->offset;
  const uint16_t rows = scores->sizes[1] * 16;
  const uint32_t sn = scores->strides[0], sm = scores->strides[1];
  const uint32_t pn = p->strides[0], pm = p->strides[1];

  __VEC_SCOPE__ {
    MaskReg halves = CreateMask<half, MaskPattern::ALL>();
    MaskReg floats = CreateMask<float, MaskPattern::ALL>();
    MaskReg bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    RegTensor<uint16_t> lane, row;
    Arange((RegTensor<int16_t> &)lane, int16_t(0));
    ShiftRights(row, lane, int16_t(4), halves);
    RegTensor<uint8_t> indices;
    LoadAlign(indices, lut);

    RegTensor<half> x0_0, x1_0, x0_1, x1_1, xmax_0, xmax_1, previous, mn, packed_m;
    RegTensor<float> e0_0, e1_0, e2_0, e3_0, e0_1, e1_1, e2_1, e3_1, sum_0, sum_1;
    RegTensor<float8_e4m3_t> f0_0, f1_0, f2_0, f3_0, f0_1, f1_1, f2_1, f3_1;
    RegTensor<uint8_t> joined_0, part_0, reordered_0, joined_1, part_1, reordered_1;
    UnalignRegForStore um, us;

    for (uint16_t r = 0; r < rows; r += 8) {
      const uint32_t soff = (r / 16) * sm + (r % 16) * 16;
      const uint32_t pof  = (r / 16) * pm + (r % 16) * 32;

      LoadAlign(xmax_0, s + soff);
      LoadAlign(xmax_1, s + 16 * sn + soff);
      for (uint16_t k = 1; k < 16; ++k) {
        LoadAlign(x0_0, s + k * sn + soff);
        LoadAlign(x0_1, s + (16 + k) * sn + soff);
        Max(xmax_0, xmax_0, x0_0, halves);
        Max(xmax_1, xmax_1, x0_1, halves);
      }
      Max(xmax_0, xmax_0, xmax_1, halves);

      ReduceDataBlock<ReduceType::MAX>(packed_m, xmax_0, halves);
      Gather(mn, packed_m, row);
      LoadAlign<half, LoadDist::DIST_E2B_B16>(previous, mi + r);
      Max(mn, mn, previous, halves);
      ReduceDataBlock<ReduceType::MAX>(packed_m, mn, halves);
      StoreUnAlign(mo, packed_m, um, 8);

      Duplicate(sum_0, 0.0f, floats);
      Duplicate(sum_1, 0.0f, floats);

      for (uint16_t k = 0; k < 8; ++k) {
        const uint16_t col0 = 2 * k;
        const uint16_t col1 = 16 + 2 * k;

        LoadAlign(x0_0, s + col0 * sn + soff);
        LoadAlign(x1_0, s + (col0 + 1) * sn + soff);
        LoadAlign(x0_1, s + col1 * sn + soff);
        LoadAlign(x1_1, s + (col1 + 1) * sn + soff);

        FusedExpSub<float, half, RegLayout::ZERO>(e0_0, x0_0, mn, halves);
        FusedExpSub<float, half, RegLayout::ONE >(e2_0, x0_0, mn, halves);
        FusedExpSub<float, half, RegLayout::ZERO>(e1_0, x1_0, mn, halves);
        FusedExpSub<float, half, RegLayout::ONE >(e3_0, x1_0, mn, halves);
        FusedExpSub<float, half, RegLayout::ZERO>(e0_1, x0_1, mn, halves);
        FusedExpSub<float, half, RegLayout::ONE >(e2_1, x0_1, mn, halves);
        FusedExpSub<float, half, RegLayout::ZERO>(e1_1, x1_1, mn, halves);
        FusedExpSub<float, half, RegLayout::ONE >(e3_1, x1_1, mn, halves);

        Add(sum_0, sum_0, e0_0, floats);
        Add(sum_0, sum_0, e2_0, floats);
        Add(sum_0, sum_0, e1_0, floats);
        Add(sum_0, sum_0, e3_0, floats);
        Add(sum_1, sum_1, e0_1, floats);
        Add(sum_1, sum_1, e2_1, floats);
        Add(sum_1, sum_1, e1_1, floats);
        Add(sum_1, sum_1, e3_1, floats);

        Cast<float8_e4m3_t, float, cast0   >(f0_0, e0_0, floats);
        Cast<float8_e4m3_t, float, f16Cast2>(f2_0, e2_0, floats);
        Cast<float8_e4m3_t, float, cast1   >(f1_0, e1_0, floats);
        Cast<float8_e4m3_t, float, f16Cast3>(f3_0, e3_0, floats);
        Cast<float8_e4m3_t, float, cast0   >(f0_1, e0_1, floats);
        Cast<float8_e4m3_t, float, f16Cast2>(f2_1, e2_1, floats);
        Cast<float8_e4m3_t, float, cast1   >(f1_1, e1_1, floats);
        Cast<float8_e4m3_t, float, f16Cast3>(f3_1, e3_1, floats);

        Or(joined_0, (RegTensor<uint8_t> &)f0_0, (RegTensor<uint8_t> &)f2_0, bytes);
        Or(part_0,   (RegTensor<uint8_t> &)f1_0, (RegTensor<uint8_t> &)f3_0, bytes);
        Or(joined_0, joined_0, part_0, bytes);
        Or(joined_1, (RegTensor<uint8_t> &)f0_1, (RegTensor<uint8_t> &)f2_1, bytes);
        Or(part_1,   (RegTensor<uint8_t> &)f1_1, (RegTensor<uint8_t> &)f3_1, bytes);
        Or(joined_1, joined_1, part_1, bytes);

        Gather(reordered_0, joined_0, indices);
        Gather(reordered_1, joined_1, indices);

        StoreAlign(po + (col0 / 2) * pn + pof, reordered_0, bytes);
        StoreAlign(po + (col1 / 2) * pn + pof, reordered_1, bytes);
      }

      Add(sum_0, sum_0, sum_1, floats);
      ReduceDataBlock<ReduceType::SUM>(sum_0, sum_0, floats);
      StoreUnAlign(so, sum_0, us, 8);                     // block_sum
    }
    StoreUnAlignPost(mo, um, 0);
    StoreUnAlignPost(so, us, 0);
  }
}
