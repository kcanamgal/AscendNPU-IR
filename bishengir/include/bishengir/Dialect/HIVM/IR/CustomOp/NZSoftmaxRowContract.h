//===- NZSoftmaxRowContract.h - Builtin NZ row contract -----------*- C++
//-*-===//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef BISHENGIR_DIALECT_HIVM_IR_CUSTOMOP_NZSOFTMAXROWCONTRACT_H
#define BISHENGIR_DIALECT_HIVM_IR_CUSTOMOP_NZSOFTMAXROWCONTRACT_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"

namespace mlir::hivm {

/// The builtin implements independent rows and fully overwrites its outputs.
/// This contract is derived from builtin identity, never a caller purity hint.
/// Version 2 ABI: FP32 NZ16 scores, FP32 old m and i8 LUT -> FP8 NZ32 P,
/// FP32 new m and current block sum. Running l and alpha remain caller-owned.
/// N=512 additionally accepts FP16 score/old m/new m with FP32 block sum.
/// Its P strides are [64*R,512,32,1] in a shared R*512*2-byte root.
/// N=256: M=64/128 before splitting, M=32/64 afterwards (unchanged).
/// Restricted N=512: M=128 before two-AIV splitting, M=64 afterwards;
/// standalone calls also accept M=32/64/128. A row block is 16 rows:
/// NZ axis 1 corresponds to 16 entries of state axis 0.
/// N=512 requires a single score slot and a same-root strided P view from
/// dedicated bufferization, plus a matching dedicated kernel template.
/// This ABI checks shapes/layouts, not buffer roots, slot count or in-place
/// implementation availability. R=M is the row count of this call; strides
/// below are in each memref's element units, not bytes.
inline bool hasNZSoftmaxRowABI(CustomOp op) {
  if (op.getName() != CustomOp::kBuiltinOnlineSoftmaxNZName ||
      op.getInputs().size() != 3 || op.getOutputs().size() != 3 ||
      !op.getTempBuffers().empty() ||
      (op.getCoreType() && op.getCoreType() != TCoreType::VECTOR))
    return false;
  SmallVector<ShapedType> types;
  for (Value value : op->getOperands()) {
    auto type = dyn_cast<ShapedType>(value.getType());
    if (!type || !type.hasRank() || !type.hasStaticShape())
      return false;
    types.push_back(type);
  }
  auto score = types[0];
  if (score.getRank() != 4 ||
      (score.getDimSize(0) != 16 && score.getDimSize(0) != 32) ||
      score.getDimSize(2) != 16 || score.getDimSize(3) != 16 ||
      !(score.getElementType().isF32() ||
        (score.getElementType().isF16() && score.getDimSize(0) == 32)))
    return false;
  int64_t blocks = score.getDimSize(1);
  if (blocks != 2 && blocks != 4 && blocks != 8)
    return false;
  int64_t n1 = score.getDimSize(0);
  if (types[3].getShape() != ArrayRef<int64_t>({n1 / 2, blocks, 16, 32}) ||
      !isa<Float8E4M3FNType>(types[3].getElementType()) ||
      types[2].getShape() != ArrayRef<int64_t>({256}) ||
      !types[2].getElementType().isInteger(8))
    return false;
  for (unsigned i : {1u, 4u, 5u})
    if (types[i].getShape() != ArrayRef<int64_t>({blocks * 16}) ||
        (i == 5 ? !types[i].getElementType().isF32()
                : types[i].getElementType() != score.getElementType()))
      return false;
  bool tensorForm = isa<RankedTensorType>(types[0]);
  for (auto type : types)
    if (tensorForm ? !isa<RankedTensorType>(type) : !isa<MemRefType>(type))
      return false;
  if (!tensorForm) {
    for (auto type : types) {
      SmallVector<int64_t> strides;
      int64_t offset;
#ifndef __LLVM_MAJOR_VERSION_21_COMPATIBLE__
      auto layout =
          getStridesAndOffset(cast<MemRefType>(type), strides, offset);
#else
      auto layout = cast<MemRefType>(type).getStridesAndOffset(strides, offset);
#endif
      if (failed(layout))
        return false;
      if (n1 == 32 && type.getRank() == 4) {
        // Restricted N=512 requires proven layouts, including outer strides.
        // Unknown strides cannot establish this contract. P row spacing
        // is the score's physical row size: 64 bytes (f32), 32 bytes (f16).
        int64_t rows = blocks * 16;
        int64_t scoreBytes = score.getElementType().isF16() ? 2 : 4;
        ArrayRef<int64_t> actualStrides(strides);
        if (type.getElementType() == score.getElementType()) {
          if (actualStrides != ArrayRef<int64_t>({16 * rows, 256, 16, 1}))
            return false;
        } else if (actualStrides !=
                   ArrayRef<int64_t>({32 * scoreBytes * rows,
                                      256 * scoreBytes, 16 * scoreBytes, 1})) {
          return false;
        }
        continue;
      }
      // Descriptors carry outer strides, but vector loads require contiguous
      // innermost rows and dense one-dimensional state/LUT buffers.
      // Bufferization may erase static layout information at function
      // boundaries. Unknown strides retain the builtin's contiguous-row
      // precondition; reject statically incompatible layouts.
      if ((!ShapedType::isDynamic(strides.back()) && strides.back() != 1) ||
          (type.getRank() == 4 && !ShapedType::isDynamic(strides[2]) &&
           strides[2] != type.getDimSize(3)))
        return false;
    }
  }
  if (op.getNumResults() != (tensorForm ? 3u : 0u))
    return false;
  for (unsigned i = 0; i < op.getNumResults(); ++i)
    if (op.getResult(i).getType() != types[3 + i])
      return false;
  return true;
}

inline bool hasNZSoftmaxRowContract(CustomOp op) {
  return op.getNumResults() == 3 && hasNZSoftmaxRowABI(op);
}

inline bool canPartitionNZSoftmaxRows(CustomOp op) {
  if (!hasNZSoftmaxRowContract(op))
    return false;
  auto score = cast<RankedTensorType>(op.getInputs()[0].getType());
  int64_t blocks = score.getDimSize(1);
  if (score.getDimSize(0) == 32)
    return blocks == 8; // Restricted N=512: M=128 -> two M=64 calls.
  return blocks == 4 || blocks == 8;
}

} // namespace mlir::hivm
#endif
