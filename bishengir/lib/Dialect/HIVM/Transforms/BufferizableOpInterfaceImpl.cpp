//===- BufferizableOpInterfaceImpl.cpp - Impl. of BufferizableOpInterface -===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
// This file contains code from the LLVM Project.
// Original License: Apache License v2.0 with LLVM Exceptions
// Original Copyright: NA
// Original Source:
// https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.cpp
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/IR/CustomOp/NZSoftmaxRowContract.h"
#include "bishengir/Dialect/HIVM/Transforms/BufferizableOpInterfaceImpl.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/DstBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;
using namespace hivm;
using namespace mlir::bufferization;

namespace {

/// Generic conversion for any DestinationStyleOpInterface on tensors.
static LogicalResult bufferizeDestinationStyleOpInterface(
    RewriterBase &rewriter, DestinationStyleOpInterface op,
    const BufferizationOptions &options,
    bool supportMixedTensorBufferMode = false) {
  // Take a guard before anything else.
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(op);

  // Nothing to do. This op is already bufferized.
  if (op.hasPureBufferSemantics()) {
    return success();
  }

  // Ensure op has only tensors. Allow mixed tensor-buffer mode on a per-need
  // basis.
  if (!op.hasPureTensorSemantics() && !supportMixedTensorBufferMode) {
    return op->emitError() << "op does not have tensor semantics";
  }

  // New operands for the cloned op.
  SmallVector<Value> newOperands;
  newOperands.reserve(op->getNumOperands());
  for (OpOperand &opOperand : op->getOpOperands()) {
    if (!isa<TensorType>(opOperand.get().getType())) {
      newOperands.push_back(opOperand.get());
      continue;
    }
    FailureOr<Value> buffer = getBuffer(rewriter, opOperand.get(), options);
    if (failed(buffer)) {
      return failure();
    }
    newOperands.push_back(*buffer);
  }

  // New output operands for the cloned op.
  SmallVector<Value> newOutputBuffers;
  for (OpResult opResult : op->getOpResults()) {
    OpOperand *opOperand = op.getDpsInitOperand(opResult.getResultNumber());
    FailureOr<Value> resultBuffer =
        getBuffer(rewriter, opOperand->get(), options);
    if (failed(resultBuffer)) {
      return failure();
    }
    newOutputBuffers.push_back(*resultBuffer);
  }

  // Set insertion point now that potential alloc/dealloc are introduced.
  rewriter.setInsertionPoint(op);
  // Clone the op, but use the new operands.
  clone(rewriter, op, /*newResultTypes=*/TypeRange{}, newOperands);

  // Replace the results of the old op with the new output buffers.
  replaceOpWithBufferizedValues(rewriter, op, newOutputBuffers);

  return success();
}

struct MmadL1OpInterface
    : public DstBufferizableOpInterfaceExternalModel<MmadL1OpInterface,
                                                     hivm::MmadL1Op> {

  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInput(&opOperand);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options);
  }
};

struct BatchMmadL1OpInterface
    : public DstBufferizableOpInterfaceExternalModel<
          BatchMmadL1OpInterface, hivm::BatchMmadL1Op> {

  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInput(&opOperand);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options);
  }
};

struct Conv1DL1OpInterface
    : public DstBufferizableOpInterfaceExternalModel<Conv1DL1OpInterface,
                                                     hivm::Conv1DL1Op> {
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options);
  }
};

struct Conv2DL1OpInterface
    : public DstBufferizableOpInterfaceExternalModel<Conv2DL1OpInterface,
                                                     hivm::Conv2DL1Op> {
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options);
  }
};

struct Conv3DL1OpInterface
    : public DstBufferizableOpInterfaceExternalModel<Conv3DL1OpInterface,
                                                     hivm::Conv3DL1Op> {
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options);
  }
};

struct FixpipeOpInterface
    : public DstBufferizableOpInterfaceExternalModel<FixpipeOpInterface,
                                                     hivm::FixpipeOp> {
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    if (dpsOp.hasPureBufferSemantics()) {
      return success();
    }
    if (dpsOp.hasPureTensorSemantics()) {
      return bufferizeDestinationStyleOpInterface(rewriter, dpsOp, options);
    }
    // We only handle the case where fixpipe op's input is a tensor from
    // mmad and fixpipe op's output is a memref type.
    auto srcOp = dpsOp.getDpsInputOperand(0);
    auto dstOp = dpsOp.getDpsInitOperand(0);
    if (!isa<TensorType>(srcOp->get().getType()) ||
        !isa<MemRefType>(dstOp->get().getType())) {
      return op->emitError() << "src and dst op should have tensor and memref "
                                "type, respectively";
    }
    // Take a guard before anything else.
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPoint(op);

    FailureOr<Value> buffer = getBuffer(rewriter, srcOp->get(), options);
    if (failed(buffer)) {
      return failure();
    }
    // Set insertion point now that potential alloc/dealloc are introduced.
    rewriter.setInsertionPoint(op);
    // Clone the op, but use the new operands.
    auto moduleOp = op->getParentOfType<ModuleOp>();
    if (hacc::utils::isRegBasedArch(moduleOp)) {
      // regbase: FixpipeOp may carry an extra quantScale operand.
      auto fixPipeOp = static_cast<FixpipeOp>(op);
      SmallVector<Value> opr{*buffer, dstOp->get()};
      if (fixPipeOp.getQuantScale())
        opr.push_back(fixPipeOp.getQuantScale());
      auto newOp = cast<DestinationStyleOpInterface>(
          clone(rewriter, op, /*newResultTypes=*/TypeRange{}, opr));
      rewriter.replaceOp(op, newOp);
    } else {
      // membase: original behavior with only src + dst operands.
      auto newOp = cast<DestinationStyleOpInterface>(clone(
          rewriter, op, /*newResultTypes=*/TypeRange{}, {*buffer, dstOp->get()}));
    // We need to manually replace the old op because it has memory effects
    // and won't be deleted automatically.
      rewriter.replaceOp(op, newOp);
    }
    return success();
  }

  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInput(&opOperand);
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInit(&opOperand);
  }
};

template <typename OpType>
struct NDNZConversionOpInterface
    : public DstBufferizableOpInterfaceExternalModel<
          NDNZConversionOpInterface<OpType>, OpType> {
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options);
  }
};

template <typename CustomOpT>
static std::optional<int32_t> getInplaceInputIndexForOutput(CustomOpT op,
                                                            int64_t outputIdx) {
  if (outputIdx < 0)
    return std::nullopt;

  auto argAttrs =
      op->template getAttrOfType<ArrayAttr>(CustomOpT::kArgAttrsName);
  if (!argAttrs)
    return std::nullopt;

  for (auto [inputIdx, inputAttr] : llvm::enumerate(argAttrs)) {
    if (inputIdx >= op.getInputs().size())
      break;

    auto dict = dyn_cast<DictionaryAttr>(inputAttr);
    if (!dict)
      continue;

    auto inplaceOutAttr = dyn_cast_or_null<IntegerAttr>(
        dict.get(CustomOpT::kInplaceOutsAttrName));
    if (!inplaceOutAttr)
      continue;

    if (inplaceOutAttr.getInt() == outputIdx)
      return static_cast<int32_t>(inputIdx);
  }

  return std::nullopt;
}

template <typename CustomOpT>
static std::optional<int64_t> getDpsInitIndex(CustomOpT op,
                                              OpOperand &opOperand) {
  auto dpsOp = cast<DestinationStyleOpInterface>(op.getOperation());
  if (!dpsOp.isDpsInit(&opOperand)) {
    return std::nullopt;
  }
  return opOperand.getOperandNumber() -
         dpsOp.getDpsInits().getBeginOperandIndex();
}

template <typename CustomOpT>
static bool isInplaceOutputOperand(CustomOpT op, OpOperand &opOperand) {
  auto outputIdx = getDpsInitIndex(op, opOperand);
  return outputIdx && getInplaceInputIndexForOutput(op, *outputIdx).has_value();
}

// N512 is a destructive implementation of a functional tensor operation. Do
// not extend the same-type inplace_outs contract to this byte-level alias.
static bool isN512Softmax(Operation *op) {
  auto custom = dyn_cast<hivm::CustomOp>(op);
  return custom && hasNZSoftmaxRowContract(custom) &&
         cast<RankedTensorType>(custom.getInputs()[0].getType()).getDimSize(0) ==
             32;
}

static bool isUnusedPInit(Value value) {
  if (!value.hasOneUse())
    return false;
  if (value.getDefiningOp<tensor::EmptyOp>())
    return true;
  auto alloc = value.getDefiningOp<bufferization::AllocTensorOp>();
  return alloc && !alloc.getCopy();
}

static MemRefType getN512PBufferType(CustomOp op, Attribute memorySpace) {
  auto type = cast<RankedTensorType>(op.getResult(0).getType());
  int64_t rows = type.getDimSize(1) * 16;
  int64_t scoreBytes =
      getElementTypeOrSelf(op.getInputs()[0]).isF16() ? 2 : 4;
  auto layout = StridedLayoutAttr::get(
      op.getContext(), 0,
      {32 * scoreBytes * rows, 256 * scoreBytes, 16 * scoreBytes, 1});
  return MemRefType::get(type.getShape(), type.getElementType(), layout,
                        memorySpace);
}

// Recognize the actual outlined N512 scale, not an attribute promising that an
// arbitrary call is safe. Each iteration reads one NZ row fragment before
// writing that same fragment; iterations are disjoint. No pointer may escape.
static bool isN512ScaleCall(func::CallOp call) {
  if (!call || !call->hasAttr("hivm.vector_function") ||
      call.getNumOperands() != 4 || call.getNumResults() != 1)
    return false;
  auto type = dyn_cast<MemRefType>(call.getOperand(0).getType());
  if (!type || type.getShape() != ArrayRef<int64_t>({32, 4, 16, 16}) ||
      !type.getElementType().isF32() || !type.getLayout().isIdentity() ||
      call.getOperand(3).getType() != type || call.getResult(0).getType() != type ||
      !call.getOperand(1).getType().isF32() ||
      !call.getOperand(2).getType().isF32())
    return false;
  auto func = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      call, call.getCalleeAttr());
  if (!func || func.isExternal() || !llvm::hasSingleElement(func.getBody()) ||
      !func->hasAttr("hivm.vector_function") || func.getNumArguments() != 4)
    return false;
  SmallVector<scf::ForOp> loops;
  SmallVector<vector::TransferReadOp> reads;
  SmallVector<vector::TransferWriteOp> writes;
  SmallVector<memref::SubViewOp> views;
  SmallVector<memref::CopyOp> copies;
  SmallVector<arith::MulFOp> muls;
  bool unknown = false;
  func.walk([&](Operation *nested) {
    if (auto loop = dyn_cast<scf::ForOp>(nested))
      loops.push_back(loop);
    else if (auto read = dyn_cast<vector::TransferReadOp>(nested))
      reads.push_back(read);
    else if (auto write = dyn_cast<vector::TransferWriteOp>(nested))
      writes.push_back(write);
    else if (auto view = dyn_cast<memref::SubViewOp>(nested))
      views.push_back(view);
    else if (auto copy = dyn_cast<memref::CopyOp>(nested))
      copies.push_back(copy);
    else if (auto mul = dyn_cast<arith::MulFOp>(nested))
      muls.push_back(mul);
    else if (!isa<func::FuncOp, func::ReturnOp, scf::YieldOp,
                  arith::ConstantOp, vector::BroadcastOp,
                  vector::ConstantMaskOp>(nested))
      unknown = true;
  });
  if (unknown || loops.size() != 3 || reads.size() != 1 || writes.size() != 1 ||
      muls.size() != 3 || copies.size() > 1 || views.size() != 2 + copies.size())
    return false;
  // walk() is postorder; put the canonical perfect nest in outer-first order.
  std::reverse(loops.begin(), loops.end());
  for (unsigned i = 0; i != 3; ++i) {
    auto loop = loops[i];
    if (loop->getParentOp() != (i ? loops[i - 1].getOperation() : func.getOperation()) ||
        loop.getNumRegionIterArgs() != 1 ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()) ||
        getConstantIntValue(loop.getUpperBound()) != type.getDimSize(i) ||
        loop.getInitArgs()[0] != (i ? loops[i - 1].getRegionIterArgs()[0]
                                    : func.getArgument(3)))
      return false;
    Value yielded = cast<scf::YieldOp>(loop.getBody()->getTerminator()).getOperand(0);
    if (yielded != (i == 2 ? loop.getRegionIterArgs()[0] : loops[i + 1].getResult(0)))
      return false;
  }
  auto ret = dyn_cast<func::ReturnOp>(func.getBody().front().getTerminator());
  if (!ret || ret.getNumOperands() != 1 || ret.getOperand(0) != loops[0].getResult(0))
    return false;
  auto isFragment = [&](Value value, Value source) {
    auto view = value.getDefiningOp<memref::SubViewOp>();
    if (!view || view.getSource() != source ||
        view->getBlock() != loops[2].getBody() ||
        view.getStaticSizes() != ArrayRef<int64_t>({1, 1, 1, 16}) ||
        view.getStaticStrides() != ArrayRef<int64_t>({1, 1, 1, 1}))
      return false;
    auto offsets = view.getMixedOffsets();
    for (unsigned i = 0; i != 3; ++i)
      if (offsets[i] != OpFoldResult(loops[i].getInductionVar()))
        return false;
    return getConstantIntValue(offsets[3]) == 0;
  };
  auto read = reads.front();
  auto write = writes.front();
  Value dst = loops[2].getRegionIterArgs()[0];
  if (!isFragment(read.getSource(), func.getArgument(0)) ||
      !isFragment(write.getSource(), dst) ||
      read->getBlock() != write->getBlock() || !read->isBeforeInBlock(write) ||
      read.getPermutationMap() != write.getPermutationMap() ||
      !read.getPermutationMap().isIdentity() || !read.getMask() ||
      read.getMask() != write.getMask() ||
      read.getVectorType().getShape() != ArrayRef<int64_t>({1, 1, 1, 64}) ||
      !llvm::all_of(read.getIndices(), [](Value v) { return matchPattern(v, m_Zero()); }) ||
      !llvm::all_of(write.getIndices(), [](Value v) { return matchPattern(v, m_Zero()); }))
    return false;
  auto mask = read.getMask().getDefiningOp<vector::ConstantMaskOp>();
  if (!mask || mask.getMaskDimSizes().size() != 4)
    return false;
  for (unsigned i = 0; i != 4; ++i)
    if (cast<IntegerAttr>(mask.getMaskDimSizes()[i]).getInt() != (i == 3 ? 16 : 1))
      return false;
  Value product = read.getResult();
  for (auto mul : muls) {
    if (mul.getLhs() != product || mul.getFastmath() != arith::FastMathFlags::none ||
        mul->getBlock() != read->getBlock())
      return false;
    auto broadcast = mul.getRhs().getDefiningOp<vector::BroadcastOp>();
    if (broadcast) {
      if (broadcast.getSource() != func.getArgument(1) &&
          broadcast.getSource() != func.getArgument(2))
        return false;
    } else if (!mul.getRhs().getDefiningOp<arith::ConstantOp>()) {
      return false;
    }
    product = mul.getResult();
  }
  if (write.getVector() != product)
    return false;
  for (auto copy : copies)
    if (!isFragment(copy.getSource(), dst) || !isFragment(copy.getTarget(), dst) ||
        copy->getBlock() != write->getBlock() || !write->isBeforeInBlock(copy))
      return false;
  return true;
}

// Old-root accesses must precede the first destructive write: scale when its
// destination is reused, otherwise custom. The shared allocation may dominate
// that block, but aliases in another branch/iteration are rejected. A mark is
// metadata, not an access; only the proven scale call may return alias.
static bool hasExclusiveN512Root(Value root, Value score, CustomOp op,
                                func::CallOp scale = nullptr) {
  if (scale && (scale->getBlock() != op->getBlock() ||
                !scale->isBeforeInBlock(op.getOperation())))
    return false;
  SmallVector<Value> worklist{root};
  llvm::DenseSet<Value> visited;
  auto tensor = op.getInputs()[0].getDefiningOp<bufferization::ToTensorOp>();
  // Generic bufferization introduces to_tensor bridges without restrict or
  // writable flags. Prove ownership from the allocation, not those bridges.
  if (!tensor || tensor.getMemref() != score ||
      !op.getInputs()[0].hasOneUse())
    return false;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    for (Operation *user : value.getUsers()) {
      if (user == tensor.getOperation())
        continue;
      if (auto mark = dyn_cast<annotation::MarkOp>(user)) {
        if (value == root && mark->hasAttr(HIVMTightlyCoupledBufferAttr::name))
          continue;
        return false;
      }
      if (user->getBlock() != op->getBlock() ||
          !user->isBeforeInBlock(op.getOperation()))
        return false;
      if (scale && user == scale.getOperation()) {
        if (value != scale.getOperand(0))
          return false;
        worklist.push_back(scale.getResult(0));
        continue;
      }
      // Replacing scale's private destination clobbers the old root here,
      // before custom. Do not allow intervening accesses through any alias.
      if (scale && !user->isBeforeInBlock(scale.getOperation()))
        return false;
      if (isa<memref::ViewOp, memref::SubViewOp, memref::CastOp,
              memref::ReinterpretCastOp, memref::MemorySpaceCastOp>(user)) {
        worklist.push_back(user->getResult(0));
        continue;
      }
      if (auto toTensor = dyn_cast<bufferization::ToTensorOp>(user)) {
        if (toTensor->use_empty())
          continue;
        return false;
      }
      if (isa<memref::LoadOp, memref::CopyOp>(user))
        continue;
      if (auto store = dyn_cast<memref::StoreOp>(user)) {
        if (store.getMemref() == value)
          continue;
        return false;
      }
      // Known non-capturing HIVM buffer instructions, not arbitrary custom calls.
      if (!isa<hivm::CustomOp, hivm::CustomMacroOp>(user) &&
          (isa<hivm::HIVMStructuredOp, hivm::FixpipeOp, hivm::CopyOp>(user))) {
        auto dps = dyn_cast<DestinationStyleOpInterface>(user);
        if (dps && dps.hasPureBufferSemantics() &&
            user->getNumResults() == 0 && user->getNumRegions() == 0)
          continue;
      }
      return false;
    }
  }
  return true;
}

// FP16 paired slots are a separate ownership case. Do not broaden the FP32
// scale proof: a selector must expose exactly two private, tied UB allocations.
static Operation *getF16ScoreSelector(Value value) {
  while (true) {
    if (auto cast = value.getDefiningOp<memref::MemorySpaceCastOp>())
      value = cast.getSource();
    else if (auto cast = value.getDefiningOp<memref::CastOp>())
      value = cast.getSource();
    else if (auto selector = value.getDefiningOp<scf::IfOp>())
      return selector;
    else if (auto selector = value.getDefiningOp<arith::SelectOp>())
      return selector;
    else
      return nullptr;
  }
}

static LogicalResult bufferizeSelectedF16N512(
    CustomOp op, Value score, Operation *selector, RewriterBase &rewriter,
    const BufferizationOptions &options) {
  auto reject = [&]() {
    return op.emitOpError("N512 in-place cannot prove an exclusive local score "
                          "allocation: FP16 requires an exclusive two-root "
                          "whole-slot selector; copy fallback is forbidden");
  };
  auto ifSelector = dyn_cast<scf::IfOp>(selector);
  auto selectSelector = dyn_cast<arith::SelectOp>(selector);
  if (!ifSelector && !selectSelector)
    return reject();
  Value selectorResult = selector->getResult(0);
  Value selectorCondition = ifSelector ? ifSelector.getCondition()
                                       : selectSelector.getCondition();
  auto scoreType = dyn_cast<MemRefType>(score.getType());
  if (!scoreType || scoreType.getShape() != ArrayRef<int64_t>({32, 4, 16, 16}) ||
      !scoreType.getElementType().isF16() || selector->getNumResults() != 1 ||
      (ifSelector && !ifSelector.elseBlock()) ||
      selector->getBlock() != op->getBlock() ||
      !selector->isBeforeInBlock(op))
    return reject();
  auto selectedType = dyn_cast<MemRefType>(selectorResult.getType());
  auto isUBOrGeneric = [](MemRefType type) {
    return type && (!type.getMemorySpace() ||
                    getOptionalHIVMAddressSpace(type) == AddressSpace::UB);
  };
  if (!isUBOrGeneric(scoreType) || !isUBOrGeneric(selectedType))
    return reject();

  SmallVector<memref::AllocOp> allocations;
  SmallVector<int64_t> ids;
  SmallVector<SmallVector<Operation *>> branchWaits(2);
  SmallVector<std::pair<Value, Block *>> selectorInputs;
  if (ifSelector) {
    for (Block *block : {ifSelector.thenBlock(), ifSelector.elseBlock()}) {
      auto yield = dyn_cast<scf::YieldOp>(block->getTerminator());
      if (!yield || yield.getNumOperands() != 1)
        return reject();
      selectorInputs.push_back({yield.getOperand(0), block});
    }
  } else {
    selectorInputs.push_back({selectSelector.getTrueValue(), nullptr});
    selectorInputs.push_back({selectSelector.getFalseValue(), nullptr});
  }
  unsigned branchIndex = 0;
  for (auto [rootValue, block] : selectorInputs) {
    Value value = rootValue;
    llvm::DenseSet<Operation *> path;
    if (block)
      path.insert(block->getTerminator());
    else
      path.insert(selector);
    // One-shot bufferization may leave tensor bridges or a layout-erasing
    // memref.cast. Only address-preserving, single-use chains are admitted.
    while (Operation *def = value.getDefiningOp()) {
      if (block && def->getBlock() != block)
        break;
      if (!block && isa<memref::AllocOp>(def))
        break;
      if (!llvm::all_of(value.getUsers(), [&](Operation *user) {
            return path.contains(user) ||
                   (isa<bufferization::ToTensorOp>(user) && user->use_empty());
          }))
        return reject();
      path.insert(def);
      if (auto cast = dyn_cast<memref::MemorySpaceCastOp>(def))
        value = cast.getSource();
      else if (auto cast = dyn_cast<memref::CastOp>(def))
        value = cast.getSource();
      else if (auto bridge = dyn_cast<bufferization::ToMemrefOp>(def))
        value = bridge.getTensor();
      else if (auto bridge = dyn_cast<bufferization::ToTensorOp>(def))
        value = bridge.getMemref();
      else
        return reject();
    }
    if (block) {
      for (Operation &nested : *block) {
        if (path.contains(&nested))
          continue;
        // Slot selection may be guarded by the cross-core ready wait. Preserve
        // that exact zero-operand barrier when rebuilding the raw-root selector;
        // it cannot observe or capture either allocation.
        if (isa<hivm::SyncBlockWaitOp>(nested) &&
            nested.getNumOperands() == 0 && nested.getNumResults() == 0 &&
            nested.getNumRegions() == 0) {
          branchWaits[branchIndex].push_back(&nested);
          continue;
        }
        // Dead to_tensor bridges are introduced by generic bufferization. They
        // do not observe memory; no other unproven operation is allowed here.
        auto bridge = dyn_cast<bufferization::ToTensorOp>(&nested);
        if (!bridge || !bridge->use_empty())
          return reject();
      }
    }
    auto alloc = value.getDefiningOp<memref::AllocOp>();
    if (!alloc || alloc.getType().getShape() !=
                      ArrayRef<int64_t>({32, 4, 16, 16}) ||
        !alloc.getType().getElementType().isF16() ||
        !alloc.getType().getLayout().isIdentity() ||
        getOptionalHIVMAddressSpace(alloc.getType()) != AddressSpace::UB)
      return reject();
    Operation *ancestor = alloc->getBlock()->findAncestorOpInBlock(*selector);
    if (!ancestor || !alloc->isBeforeInBlock(ancestor))
      return reject();
    std::optional<int64_t> id;
    for (Operation *user : value.getUsers()) {
      if (path.contains(user))
        continue;
      if (auto bridge = dyn_cast<bufferization::ToTensorOp>(user)) {
        if (bridge->use_empty())
          continue;
      }
      auto mark = dyn_cast<annotation::MarkOp>(user);
      auto attr = mark ? mark->getAttrOfType<HIVMTightlyCoupledBufferAttr>(
                             HIVMTightlyCoupledBufferAttr::name)
                       : HIVMTightlyCoupledBufferAttr{};
      if (!attr || !attr.getId() || id ||
          mark->getBlock() != alloc->getBlock() ||
          !mark->isBeforeInBlock(ancestor))
        return reject();
      id = *attr.getId();
    }
    if (!id)
      return reject();
    allocations.push_back(alloc);
    ids.push_back(*id);
    ++branchIndex;
  }
  if (allocations[0] == allocations[1] || ids[0] == ids[1] ||
      allocations[0]->getBlock() != allocations[1]->getBlock())
    return reject();

  auto tensor = op.getInputs()[0].getDefiningOp<bufferization::ToTensorOp>();
  if (!tensor || tensor.getMemref() != score)
    return reject();
  SmallVector<Value> pending{selectorResult};
  llvm::DenseSet<Value> visited;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    for (Operation *user : value.getUsers()) {
      if (user == tensor.getOperation())
        continue;
      if (auto bridge = dyn_cast<bufferization::ToTensorOp>(user)) {
        if (bridge->use_empty())
          continue;
      }
      if (user->getBlock() != op->getBlock() || !user->isBeforeInBlock(op) ||
          !isa<memref::CastOp, memref::MemorySpaceCastOp>(user))
        return reject();
      pending.push_back(user->getResult(0));
    }
  }
  // All proof and buffer acquisition precede mutations. No score/P copy or
  // allocation can repair an unproven branch, root, or post-write alias.
  SmallVector<Value> operands{score};
  for (unsigned index : {1u, 2u, 4u, 5u}) {
    auto other = getBuffer(rewriter, op->getOperand(index), options);
    if (failed(other))
      return failure();
    operands.push_back(*other);
  }
  auto rawType = MemRefType::get({65536}, rewriter.getI8Type(), AffineMap{},
                                allocations[0].getType().getMemorySpace());
  SmallVector<Value> roots;
  for (auto alloc : allocations) {
    rewriter.setInsertionPoint(alloc);
    auto raw = rewriter.create<memref::AllocOp>(op.getLoc(), rawType);
    raw->setAttrs(alloc->getAttrs());
    if (!raw.getAlignmentAttr() || raw.getAlignmentAttr().getInt() < 32)
      raw.setAlignmentAttr(rewriter.getI64IntegerAttr(32));
    auto zero = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0);
    auto view = rewriter.create<memref::ViewOp>(
        op.getLoc(), alloc.getType(), raw, zero, ValueRange{});
    rewriter.replaceOp(alloc, view.getResult());
    roots.push_back(raw);
  }
  rewriter.setInsertionPoint(selector);
  Value selectedRoot;
  if (ifSelector) {
    auto selected = rewriter.create<scf::IfOp>(
        selector->getLoc(), TypeRange{rawType}, selectorCondition, true);
    selected->setAttrs(selector->getAttrs());
    rewriter.setInsertionPointToStart(selected.thenBlock());
    for (Operation *wait : branchWaits[0])
      rewriter.clone(*wait);
    rewriter.create<scf::YieldOp>(op.getLoc(), roots[0]);
    rewriter.setInsertionPointToStart(selected.elseBlock());
    for (Operation *wait : branchWaits[1])
      rewriter.clone(*wait);
    rewriter.create<scf::YieldOp>(op.getLoc(), roots[1]);
    selectedRoot = selected.getResult(0);
  } else {
    auto selected = rewriter.create<arith::SelectOp>(
        selector->getLoc(), selectorCondition, roots[0], roots[1]);
    selected->setAttrs(selector->getAttrs());
    selectedRoot = selected.getResult();
  }
  rewriter.setInsertionPoint(selector);
  auto castRoot = [&](Attribute space) -> Value {
    if (space == rawType.getMemorySpace())
      return selectedRoot;
    auto type = MemRefType::get({65536}, rewriter.getI8Type(), AffineMap{}, space);
    return rewriter.create<memref::MemorySpaceCastOp>(
        op.getLoc(), type, selectedRoot);
  };
  auto zero = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0);
  auto oldType = cast<MemRefType>(selectorResult.getType());
  auto denseType = MemRefType::get({32, 4, 16, 16}, rewriter.getF16Type(),
                                  AffineMap{}, oldType.getMemorySpace());
  Value dense = rewriter.create<memref::ViewOp>(
      op.getLoc(), denseType, castRoot(oldType.getMemorySpace()), zero,
      ValueRange{});
  Value replacement = dense;
  if (denseType != oldType)
    replacement = rewriter.create<memref::CastOp>(op.getLoc(), oldType, dense);
  rewriter.replaceOp(selector, replacement);

  rewriter.setInsertionPoint(op);
  Value root = castRoot(scoreType.getMemorySpace());
  auto scoreViewType = MemRefType::get({32, 4, 16, 16}, rewriter.getF16Type(),
                                      AffineMap{}, scoreType.getMemorySpace());
  operands[0] = dense;
  if (denseType.getMemorySpace() != scoreType.getMemorySpace())
    operands[0] = rewriter.create<memref::MemorySpaceCastOp>(
        op.getLoc(), scoreViewType, dense);
  auto pType = getN512PBufferType(op, scoreType.getMemorySpace());
  auto flatType = MemRefType::get({65536}, pType.getElementType(), AffineMap{},
                                 pType.getMemorySpace());
  auto flat = rewriter.create<memref::ViewOp>(op.getLoc(), flatType, root, zero,
                                            ValueRange{});
  auto p = rewriter.create<memref::ReinterpretCastOp>(
      op.getLoc(), pType, flat, 0, pType.getShape(),
      ArrayRef<int64_t>({4096, 512, 32, 1}));
  operands.insert(operands.begin() + 3, p.getResult());
  Operation *pInit = op.getOutputs()[0].getDefiningOp();
  clone(rewriter, op, /*newResultTypes=*/TypeRange{}, operands);
  replaceOpWithBufferizedValues(rewriter, op,
                               {p.getResult(), operands[4], operands[5]});
  if (pInit->use_empty())
    rewriter.eraseOp(pInit);
  return success();
}

static LogicalResult bufferizeN512Softmax(
    CustomOp op, RewriterBase &rewriter, const BufferizationOptions &options) {
  if (options.copyBeforeWrite || !op.getInputs()[0].hasOneUse() ||
      !isUnusedPInit(op.getOutputs()[0]))
    return op.emitOpError("N512 in-place requires an exclusive score and an "
                          "unused P initializer; copy fallback is forbidden");

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(op);
  FailureOr<Value> buffer = getBuffer(rewriter, op.getInputs()[0], options);
  if (failed(buffer))
    return failure();
  Value score = *buffer;
  auto scoreType = dyn_cast<MemRefType>(score.getType());
  if (scoreType && scoreType.getElementType().isF16())
    if (auto selected = getF16ScoreSelector(score))
      return bufferizeSelectedF16N512(op, score, selected, rewriter, options);
  if (!scoreType || !scoreType.getLayout().isIdentity())
    return op.emitOpError("N512 in-place requires a dense identity score buffer");

  // Outlining has separated the pointwise input and DPS output. Reunite them
  // only after proving the complete callee and the old root's caller liveness.
  auto scale = score.getDefiningOp<func::CallOp>();
  bufferization::ToMemrefOp scaleDst;
  bufferization::AllocTensorOp scaleAlloc;
  memref::AllocOp materializedScaleAlloc;
  SmallVector<Operation *> deadScaleBridges;
  Value source = score;
  if (scale) {
    if (!isN512ScaleCall(scale) || !score.hasOneUse())
      return op.emitOpError("N512 in-place cannot prove the outlined scale call");
    scaleDst = scale.getOperand(3).getDefiningOp<bufferization::ToMemrefOp>();
    if (scaleDst)
      scaleAlloc = scaleDst.getTensor().getDefiningOp<bufferization::AllocTensorOp>();
    materializedScaleAlloc = scale.getOperand(3).getDefiningOp<memref::AllocOp>();
    bool privateDst = scaleDst && scaleDst->hasOneUse() && scaleAlloc &&
                      scaleAlloc->hasOneUse() && !scaleAlloc.getCopy();
    if (materializedScaleAlloc && materializedScaleAlloc->getBlock() == scale->getBlock()) {
      privateDst = true;
      for (Operation *user : materializedScaleAlloc->getUsers()) {
        if (user == scale.getOperation())
          continue;
        if (isa<bufferization::ToTensorOp>(user) && user->use_empty())
          deadScaleBridges.push_back(user);
        else
          privateDst = false;
      }
    }
    if (!privateDst || scale.getOperand(0) == scale.getOperand(3))
      return op.emitOpError("N512 scale destination must be a private empty allocation");
    source = scale.getOperand(0);
  }
  Value root = source;
  if (auto cast = root.getDefiningOp<memref::MemorySpaceCastOp>())
    root = cast.getSource();
  if (auto view = root.getDefiningOp<memref::ViewOp>()) {
    if (!matchPattern(view.getByteShift(), m_Zero()))
      return op.emitOpError("N512 in-place requires a zero-offset score view");
    root = view.getSource();
  }
  auto alloc = root.getDefiningOp<memref::AllocOp>();
  int64_t scoreBytes = scoreType.getElementType().isF16() ? 2 : 4;
  int64_t bytes = scoreType.getNumElements() * scoreBytes;
  auto rootType = dyn_cast<MemRefType>(root.getType());
  bool byteRoot = rootType && rootType.getRank() == 1 &&
                  rootType.getElementType().isInteger(8) &&
                  rootType.hasStaticShape() && rootType.getDimSize(0) == bytes &&
                  rootType.getLayout().isIdentity();
  bool sharedRoot = alloc && rootType &&
                    rootType.getShape() == ArrayRef<int64_t>({32, 4, 16, 16}) &&
                    getOptionalHIVMAddressSpace(rootType) == AddressSpace::UB &&
                    llvm::any_of(root.getUsers(), [](Operation *user) {
                      return isa<annotation::MarkOp>(user) &&
                             user->hasAttr(HIVMTightlyCoupledBufferAttr::name);
                    });
  Operation *ancestor = alloc ? alloc->getBlock()->findAncestorOpInBlock(*op) : nullptr;
  if (!alloc || !ancestor || !alloc->isBeforeInBlock(ancestor) ||
      (alloc->getBlock() != op->getBlock() && !sharedRoot) ||
      (!byteRoot && (rootType.getShape() != scoreType.getShape() ||
                     rootType.getElementType() != scoreType.getElementType() ||
                     !rootType.getLayout().isIdentity())) ||
      !hasExclusiveN512Root(root, score, op, scale))
    return op.emitOpError("N512 in-place cannot prove an exclusive local score "
                          "allocation with no later old-score/alias uses");
  if (byteRoot && (!alloc.getAlignmentAttr() ||
                   alloc.getAlignmentAttr().getInt() < 32))
    return op.emitOpError("N512 in-place byte root requires >=32-byte alignment");

  // Resolve the other buffers before changing any allocation. P's placeholder
  // is intentionally never passed to getBuffer: no P allocation or copy.
  SmallVector<Value> operands{score};
  for (unsigned index : {1u, 2u, 4u, 5u}) {
    auto other = getBuffer(rewriter, op->getOperand(index), options);
    if (failed(other))
      return failure();
    operands.push_back(*other);
  }
  if (!byteRoot) {
    rewriter.setInsertionPoint(alloc);
    auto byteType = MemRefType::get({bytes}, rewriter.getI8Type(), AffineMap{},
                                   rootType.getMemorySpace());
    auto raw = rewriter.create<memref::AllocOp>(op.getLoc(), byteType);
    raw->setAttrs(alloc->getAttrs());
    if (!raw.getAlignmentAttr() || raw.getAlignmentAttr().getInt() < 32)
      raw.setAlignmentAttr(rewriter.getI64IntegerAttr(32));
    auto zero = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0);
    auto dense = rewriter.create<memref::ViewOp>(
        op.getLoc(), rootType, raw, zero, ValueRange{});
    bool directSource = source == root;
    rewriter.replaceOp(alloc, dense.getResult());
    root = raw.getResult();
    if (directSource)
      source = dense.getResult();
  }
  if (scale) {
    scale.getOperandsMutable()[3].set(source);
    rewriter.replaceAllUsesWith(scale.getResult(0), source);
    if (materializedScaleAlloc) {
      for (Operation *bridge : deadScaleBridges)
        rewriter.eraseOp(bridge);
      rewriter.eraseOp(materializedScaleAlloc);
    } else {
      rewriter.eraseOp(scaleDst);
      rewriter.eraseOp(scaleAlloc);
    }
  }
  score = source;
  operands[0] = score;

  rewriter.setInsertionPoint(op);
  if (cast<MemRefType>(root.getType()).getMemorySpace() != scoreType.getMemorySpace()) {
    auto rawType = cast<MemRefType>(root.getType());
    auto castType = MemRefType::get(rawType.getShape(), rawType.getElementType(),
                                   rawType.getLayout(), scoreType.getMemorySpace());
    root = rewriter.create<memref::MemorySpaceCastOp>(op.getLoc(), castType, root);
  }
  auto zero = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0);
  auto pType = getN512PBufferType(op, scoreType.getMemorySpace());
  auto flatType = MemRefType::get({bytes}, pType.getElementType(), AffineMap{},
                                 pType.getMemorySpace());
  auto flat = rewriter.create<memref::ViewOp>(op.getLoc(), flatType, root, zero,
                                            ValueRange{});
  int64_t rows = scoreType.getDimSize(1) * 16;
  SmallVector<int64_t> strides{32 * scoreBytes * rows, 256 * scoreBytes,
                               16 * scoreBytes, 1};
  auto p = rewriter.create<memref::ReinterpretCastOp>(
      op.getLoc(), pType, flat, 0, pType.getShape(), strides);
  operands.insert(operands.begin() + 3, p.getResult());
  Operation *pInit = op.getOutputs()[0].getDefiningOp();
  clone(rewriter, op, /*newResultTypes=*/TypeRange{}, operands);
  replaceOpWithBufferizedValues(rewriter, op,
                               {p.getResult(), operands[4], operands[5]});
  if (pInit->use_empty())
    rewriter.eraseOp(pInit);
  return success();
}

template <typename CustomOpT>
struct HIVMCustomOpInterface
    : public DstBufferizableOpInterfaceExternalModel<
          HIVMCustomOpInterface<CustomOpT>, CustomOpT> {
  using Base = DstBufferizableOpInterfaceExternalModel<
      HIVMCustomOpInterface<CustomOpT>, CustomOpT>;

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &operand,
                               const AnalysisState &state) const {
    if (isN512Softmax(op))
      return operand.getOperandNumber() == 0 || operand.getOperandNumber() >= 4;
    return Base::bufferizesToMemoryWrite(op, operand, state);
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &operand,
                                      const AnalysisState &state) const {
    if (isN512Softmax(op)) {
      if (operand.getOperandNumber() == 0)
        return {{op->getResult(0), BufferRelation::Unknown}};
      if (operand.getOperandNumber() == 3)
        return {};
    }
    return Base::getAliasingValues(op, operand, state);
  }

  FailureOr<BaseMemRefType>
  getBufferType(Operation *op, Value value, const BufferizationOptions &options,
                SmallVector<Value> &invocationStack) const {
    if (isN512Softmax(op) && value == op->getResult(0)) {
      auto custom = cast<CustomOp>(op);
      auto scoreType = bufferization::getBufferType(
          custom.getInputs()[0], options, invocationStack);
      if (failed(scoreType))
        return failure();
      return getN512PBufferType(custom, scoreType->getMemorySpace());
    }
    return bufferization::detail::defaultGetBufferType(value, options,
                                                       invocationStack);
  }

  LogicalResult verifyAnalysis(Operation *op, const AnalysisState &state) const {
    if (!isN512Softmax(op))
      return success();
    if (!op->getOperand(0).hasOneUse() ||
        !isUnusedPInit(op->getOperand(3)) ||
        !state.isInPlace(op->getOpOperand(0)))
      return op->emitOpError("N512 in-place requires an exclusive score and an "
                             "unused P initializer; copy fallback is forbidden");
    return success();
  }

  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    auto customOp = cast<CustomOpT>(op);
    if (auto nz = dyn_cast<hivm::CustomOp>(op))
      if (hasNZSoftmaxRowContract(nz))
        return nz.isDpsInput(&opOperand);
    if (isInplaceOutputOperand(customOp, opOperand)) {
      return false;
    }
    return true;
  }

  bool mustBufferizeInPlace(Operation *op, OpOperand &opOperand,
                            const AnalysisState &state) const {
    if (isN512Softmax(op) && opOperand.getOperandNumber() == 0)
      return true;
    return isInplaceOutputOperand(cast<CustomOpT>(op), opOperand);
  }

  bool isNotConflicting(Operation *op, OpOperand *uRead, OpOperand *uWrite,
                        const AnalysisState &state) const {
    if (!uRead || !uWrite || uRead->getOwner() != op ||
        uWrite->getOwner() != op) {
      return false;
    }

    if (isN512Softmax(op))
      return uRead == uWrite && uRead->getOperandNumber() == 0;

    auto customOp = cast<CustomOpT>(op);
    auto outputIdx = getDpsInitIndex(customOp, *uWrite);
    if (!outputIdx) {
      return false;
    }

    auto inputIdx = getInplaceInputIndexForOutput(customOp, *outputIdx);
    if (!inputIdx) {
      return false;
    }

    return uRead->getOperandNumber() == static_cast<unsigned>(*inputIdx);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    if (isN512Softmax(op))
      return bufferizeN512Softmax(cast<CustomOp>(op), rewriter, options);
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options,
        /* supportMixedTensorBufferMode */ true);
  }
};

struct HIVMLoadOpInterface
    : public DstBufferizableOpInterfaceExternalModel<HIVMLoadOpInterface,
                                                     hivm::LoadOp> {
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options);
  }

  FailureOr<BaseMemRefType>
  getBufferType(Operation *op, Value value, const BufferizationOptions &options,
                SmallVector<Value> &invocationStack) const {
    auto loadOp = cast<hivm::LoadOp>(op);
    auto dst = loadOp.getDst();
    if (dst.getDefiningOp<tensor::EmptyOp>())
      return getMemRefTypeWithStaticIdentityLayout(
          cast<TensorType>(dst.getType()));
    auto dstMemrefType =
        bufferization::getBufferType(loadOp.getDst(), options, invocationStack);
    return dstMemrefType;
  }
};

template <typename CopyOrStoreOpT>
struct HIVMCopyOrStoreOpInterface
    : public DstBufferizableOpInterfaceExternalModel<
          HIVMCopyOrStoreOpInterface<CopyOrStoreOpT>, CopyOrStoreOpT> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInput(&opOperand);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    // Clean up copyOps inserted by NormalizeToTensorOp pass
    if (dpsOp->hasAttr("to_be_replaced")) {
      rewriter.replaceAllUsesWith(dpsOp->getResult(0),
                                  dpsOp.getDpsInputOperand(0)->get());
      rewriter.eraseOp(dpsOp);
      return success();
    }
    if (dpsOp.hasPureBufferSemantics()) {
      return success();
    }
    if (dpsOp.hasPureTensorSemantics()) {
      return bufferizeDestinationStyleOpInterface(rewriter, dpsOp, options);
    }
    // We only handle the case where fixpipe op's input is a tensor from
    // mmad and fixpipe op's output is a memref type.
    auto srcOp = dpsOp.getDpsInputOperand(0);
    auto dstOp = dpsOp.getDpsInitOperand(0);
    if (!isa<TensorType>(srcOp->get().getType()) ||
        !isa<MemRefType>(dstOp->get().getType())) {
      return op->emitError() << "src and dst op should have tensor and memref "
                                "type, respectively";
    }
    // Take a guard before anything else.
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPoint(op);

    FailureOr<Value> buffer = getBuffer(rewriter, srcOp->get(), options);
    if (failed(buffer)) {
      return failure();
    }
    // Set insertion point now that potential alloc/dealloc are introduced.
    rewriter.setInsertionPoint(op);
    // Clone the op, but use the new operands.
    auto newOp = cast<DestinationStyleOpInterface>(clone(
        rewriter, op, /*newResultTypes=*/TypeRange{}, {*buffer, dstOp->get()}));
    // We need to manually replace the old op because it has memory effects
    // and won't be deleted automatically.
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct HIVMMatmulOpInterface
    : public DstBufferizableOpInterfaceExternalModel<HIVMMatmulOpInterface,
                                                     hivm::MatmulOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInput(&opOperand);
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInit(&opOperand);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options,
        /*supportMixedTensorBufferMode=*/true);
  }
};

struct HIVMMixMatmulOpInterface
    : public DstBufferizableOpInterfaceExternalModel<HIVMMixMatmulOpInterface,
                                                     hivm::MixMatmulOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInput(&opOperand);
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInit(&opOperand);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    // The `tilingParams` operand might be already bufferized.
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options,
        /*supportMixedTensorBufferMode=*/true);
  }
};

struct HIVMMixGroupMatmulOpInterface
    : public DstBufferizableOpInterfaceExternalModel<
          HIVMMixGroupMatmulOpInterface, hivm::MixGroupMatmulOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInput(&opOperand);
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInit(&opOperand);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    // The `tilingParams` operand might be already bufferized.
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options,
        /*supportMixedTensorBufferMode=*/true);
  }
};

template <typename OpTy>
struct VectorOpInterface
    : public DstBufferizableOpInterfaceExternalModel<VectorOpInterface<OpTy>,
                                                     OpTy> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    // Operand is read if it is used in the computation.
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInput(&opOperand);
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    // Operand is written to if it is not an input/init.
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInit(&opOperand);
  }

  bool bufferizesToElementwiseAccess(Operation *op, const AnalysisState &state,
                                     ArrayRef<OpOperand *> opOperands) const {
    // Src0 and dst of elemwiseOp are not conflicting if the op bufferizes
    // to element-wise access.
    auto hivmOp = dyn_cast<HIVMStructuredOp>(op);
    return hivmOp && hivmOp.isElemwiseNaryOp();
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options);
  }
};

struct DebugOpInterface
    : public BufferizableOpInterface::ExternalModel<DebugOpInterface,
                                                    hivm::DebugOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    return true;
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    return false;
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                      const AnalysisState &state) const {
    return {};
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto debugOp = cast<hivm::DebugOp>(op);

    auto debugtype = debugOp.getDebugtype();
    auto prefix = debugOp.getPrefix();
    auto hex = debugOp.getHex();

    Value newArg;
    const auto &arg = debugOp.getArg();
    Value value = arg;
    if (isa<TensorType>(value.getType())) {
      FailureOr<Value> maybeBuffer = getBuffer(rewriter, value, options);
      if (failed(maybeBuffer))
        return failure();
      Value buffer = *maybeBuffer;
      newArg = buffer;
    } else {
      newArg = value;
    }

    auto tcoretype = debugOp.getTcoretypeAttr();
    auto memscope = debugOp.getMemscopeAttr();
    replaceOpWithNewBufferizedOp<hivm::DebugOp>(
        rewriter, op, debugtype, prefix, hex, newArg, tcoretype, memscope);

    return success();
  }
};

struct VPadOpInterface
    : public DstBufferizableOpInterfaceExternalModel<VPadOpInterface,
                                                     hivm::VPadOp> {
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    // TODO
    return failure();
  }
};

struct VConcatOpInterface
    : public DstBufferizableOpInterfaceExternalModel<VConcatOpInterface,
                                                     hivm::VConcatOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInput(&opOperand);
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInit(&opOperand);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options,
        /*supportMixedTensorBufferMode=*/true);
  }
};

/// Helper structure that iterates over all VectorOps in `OpTys` and registers
/// the `BufferizableOpInterface` with each of them.
template <typename... Ops> struct VectorOpInterfaceHelper {
  static void registerOpInterface(MLIRContext *ctx) {
    (Ops::template attachInterface<VectorOpInterface<Ops>>(*ctx), ...);
  }
};

struct BitcastOpInterface
    : public BufferizableOpInterface::ExternalModel<BitcastOpInterface,
                                                    hivm::BitcastOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    return false;
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    return false;
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                      const AnalysisState &state) const {
    return {{op->getResult(0), BufferRelation::Equivalent}};
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto bitcastOp = dyn_cast<hivm::BitcastOp>(op);
    auto resultTensorType = dyn_cast<TensorType>(bitcastOp.getType());
    if (!resultTensorType)
      return success();

    FailureOr<Value> source = getBuffer(rewriter, bitcastOp.getSrc(), options);
    if (failed(source))
      return failure();
    auto sourceType = cast<BaseMemRefType>(source->getType());

    // Result type should have same layout and address space as the source type.
    BaseMemRefType resultType;
    if (auto rankedMemRefType = dyn_cast<MemRefType>(sourceType)) {
      resultType = MemRefType::get(
          rankedMemRefType.getShape(), resultTensorType.getElementType(),
          rankedMemRefType.getLayout(), rankedMemRefType.getMemorySpace());
    } else {
      auto unrankedMemrefType = cast<UnrankedMemRefType>(sourceType);
      resultType = UnrankedMemRefType::get(resultTensorType.getElementType(),
                                           unrankedMemrefType.getMemorySpace());
    }

    replaceOpWithNewBufferizedOp<hivm::BitcastOp>(rewriter, op, resultType,
                                                  *source);
    return success();
  }
};

struct IndirectStoreOpInterface
    : public BufferizableOpInterface::ExternalModel<IndirectStoreOpInterface,
                                                    hivm::IndirectStoreOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    return opOperand.getOperandNumber() > 0;
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    return opOperand.getOperandNumber() == 0;
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                      const AnalysisState &state) const {
    return {};
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto indirectStoreOp = cast<hivm::IndirectStoreOp>(op);

    FailureOr<Value> srcBuffer =
        getBuffer(rewriter, indirectStoreOp.getSrc(), options);
    if (failed(srcBuffer))
      return failure();

    FailureOr<Value> offsetBuffer =
        getBuffer(rewriter, indirectStoreOp.getOffsets(), options);
    if (failed(offsetBuffer))
      return failure();

    auto dstBuffer = indirectStoreOp.getDst();

    FailureOr<Value> maskBuffer = failure();
    if (indirectStoreOp.getMask()) {
      maskBuffer = getBuffer(rewriter, indirectStoreOp.getMask(), options);
      if (failed(maskBuffer))
        return failure();
    }

    auto mask = indirectStoreOp.getMask();
    hivm::IndirectStoreOp newOp;
    if (mask) {
      newOp = rewriter.create<hivm::IndirectStoreOp>(
          indirectStoreOp.getLoc(),
                                               /*operands*/
          dstBuffer, *offsetBuffer, *srcBuffer, *maskBuffer);
    } else {
      newOp = rewriter.create<hivm::IndirectStoreOp>(
          indirectStoreOp.getLoc(),
                                               /*operands*/
          dstBuffer, *offsetBuffer, *srcBuffer, mask);
    }

    rewriter.replaceOp(op, newOp);

    return success();
  }
};

struct EmbeddingGatherOpInterface
    : public BufferizableOpInterface::ExternalModel<EmbeddingGatherOpInterface,
                                                    hivm::EmbeddingGatherOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    return opOperand.getOperandNumber() < 2;
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    return opOperand.getOperandNumber() == 2; // $dst
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                      const AnalysisState &state) const {
    auto gatherOp = cast<EmbeddingGatherOp>(op);
    AliasingValueList result;

    if (opOperand.getOperandNumber() == 2) { // $dst
      // dst is alias of the result
      result.addAlias(
          {AliasingValue(gatherOp->getResult(0), BufferRelation::Equivalent,
                         /*isMustAlias=*/true)});
    }

    return result;
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto gatherOp = cast<hivm::EmbeddingGatherOp>(op);

    auto srcBuffer = gatherOp.getSrc();

    FailureOr<Value> indexBuffer =
        getBuffer(rewriter, gatherOp.getIndex(), options);
    if (failed(indexBuffer))
      return failure();

    FailureOr<Value> dstBuffer =
        getBuffer(rewriter, gatherOp.getDst(), options);
    if (failed(dstBuffer))
      return failure();

    Value bound = gatherOp.getBound();
    auto offsets = gatherOp.getOffsets();
    auto numels = gatherOp.getNumels();

    rewriter.create<EmbeddingGatherOp>(gatherOp.getLoc(),
                                       /*resultType*/ TypeRange{},
                                       /*operands*/
                                       srcBuffer, *indexBuffer, *dstBuffer,
                                       bound, offsets, numels);

    if (gatherOp->getNumResults() > 0) {
      replaceOpWithBufferizedValues(rewriter, op, *dstBuffer);
    }

    return success();
  }
};

struct IndirectLoadOpInterface
    : public BufferizableOpInterface::ExternalModel<IndirectLoadOpInterface,
                                                    hivm::IndirectLoadOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    return opOperand.getOperandNumber() < 2 ||
           opOperand.getOperandNumber() == 3 ||
           opOperand.getOperandNumber() == 4;
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    return opOperand.getOperandNumber() == 2; // $dst
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                      const AnalysisState &state) const {
    auto indirectLoadOp = cast<IndirectLoadOp>(op);
    AliasingValueList result;

    if (opOperand.getOperandNumber() == 2) { // $dst
      result.addAlias({AliasingValue(indirectLoadOp->getResult(0),
                                     BufferRelation::Equivalent,
                                     /*isMustAlias=*/true)});
    }

    return result;
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto indirectLoadOp = cast<hivm::IndirectLoadOp>(op);

    auto srcBuffer = indirectLoadOp.getSrc();

    FailureOr<Value> offsetBuffer =
        getBuffer(rewriter, indirectLoadOp.getOffsets(), options);
    if (failed(offsetBuffer))
      return failure();

    FailureOr<Value> dstBuffer =
        getBuffer(rewriter, indirectLoadOp.getDst(), options);
    if (failed(dstBuffer))
      return failure();

    FailureOr<Value> maskBuffer = failure();
    if (indirectLoadOp.getMask()) {
      maskBuffer = getBuffer(rewriter, indirectLoadOp.getMask(), options);
      if (failed(maskBuffer))
        return failure();
    }

    FailureOr<Value> otherBuffer = failure();
    if (indirectLoadOp.getOther()) {
      otherBuffer = getBuffer(rewriter, indirectLoadOp.getOther(), options);
      if (failed(otherBuffer))
        return failure();
    }

    auto mask = indirectLoadOp.getMask();
    auto other = indirectLoadOp.getOther();

    if (indirectLoadOp.getMask()) {
      if (indirectLoadOp.getOther()) {
        rewriter.create<IndirectLoadOp>(indirectLoadOp.getLoc(),
                                        /*resultType*/ TypeRange{},
                                        /*operands*/
                                        srcBuffer, *offsetBuffer, *dstBuffer,
                                        *maskBuffer, *otherBuffer,
                                        indirectLoadOp.getIsVolatileAttr());
      } else {
        rewriter.create<IndirectLoadOp>(indirectLoadOp.getLoc(),
                                        /*resultType*/ TypeRange{},
                                        /*operands*/
                                        srcBuffer, *offsetBuffer, *dstBuffer,
                                        *maskBuffer, other,
                                        indirectLoadOp.getIsVolatileAttr());
      }
    } else {
      rewriter.create<IndirectLoadOp>(indirectLoadOp.getLoc(),
                                      /*resultType*/ TypeRange{},
                                      /*operands*/
                                      srcBuffer, *offsetBuffer, *dstBuffer,
                                      mask, other,
                                      indirectLoadOp.getIsVolatileAttr());
    }

    if (indirectLoadOp->getNumResults() > 0) {
      replaceOpWithBufferizedValues(rewriter, op, *dstBuffer);
    }

    return success();
  }
};

struct StrideLoadOpInterface
    : public BufferizableOpInterface::ExternalModel<StrideLoadOpInterface,
                                                    hivm::StrideLoadOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    return opOperand.getOperandNumber() == 0; // $src
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    auto strideLoadOp = cast<hivm::StrideLoadOp>(op);
    return &opOperand == &strideLoadOp.getDstMutable(); // $dst
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                      const AnalysisState &state) const {
    auto strideLoadOp = cast<StrideLoadOp>(op);
    AliasingValueList result;
    if (&opOperand == &strideLoadOp.getDstMutable()) { // $dst
      result.addAlias(
          {AliasingValue(strideLoadOp->getResult(0), BufferRelation::Equivalent,
                         /*isMustAlias=*/true)});
    }
    return result;
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto strideLoadOp = cast<hivm::StrideLoadOp>(op);

    FailureOr<Value> dstBuffer =
        getBuffer(rewriter, strideLoadOp.getDst(), options);
    if (failed(dstBuffer))
      return failure();

    rewriter.create<StrideLoadOp>(
        strideLoadOp.getLoc(),
        /*resultType*/ TypeRange{}, strideLoadOp.getSrc(), *dstBuffer,
        strideLoadOp.getOffset(), strideLoadOp.getOther(),
        strideLoadOp.getStride(), strideLoadOp.getNumel());

    if (strideLoadOp->getNumResults() > 0) {
      replaceOpWithBufferizedValues(rewriter, op, *dstBuffer);
    }

    return success();
  }
};

struct StrideStoreOpInterface
    : public BufferizableOpInterface::ExternalModel<StrideStoreOpInterface,
                                                    hivm::StrideStoreOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    auto strideStoreOp = cast<hivm::StrideStoreOp>(op);
    return &opOperand == &strideStoreOp.getSrcMutable(); // $src
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    return opOperand.getOperandNumber() == 0; // $dst
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                      const AnalysisState &state) const {
    return {};
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto strideStoreOp = cast<hivm::StrideStoreOp>(op);

    FailureOr<Value> srcBuffer =
        getBuffer(rewriter, strideStoreOp.getSrc(), options);
    if (failed(srcBuffer))
      return failure();

    rewriter.create<StrideStoreOp>(
        strideStoreOp.getLoc(), strideStoreOp.getDst(), *srcBuffer,
        strideStoreOp.getOffset(), strideStoreOp.getStride(),
        strideStoreOp.getNumel());
    rewriter.eraseOp(op);

    return success();
  }
};

struct GatherTOpInterface
    : public BufferizableOpInterface::ExternalModel<GatherTOpInterface,
                                                    hivm::GatherTOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    return opOperand.getOperandNumber() == 0 ||
           opOperand.getOperandNumber() == 1;
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    return opOperand.getOperandNumber() == 2; // $dst
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                      const AnalysisState &state) const {
    auto gatherOp = cast<GatherTOp>(op);
    AliasingValueList result;

    if (opOperand.getOperandNumber() == 2) { // $dst
      result.addAlias(
          {AliasingValue(gatherOp->getResult(0), BufferRelation::Equivalent,
                         /*isMustAlias=*/true)});
    }

    return result;
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto gatherOp = cast<hivm::GatherTOp>(op);

    auto srcBuffer = gatherOp.getSrc();

    FailureOr<Value> indexBuffer =
        getBuffer(rewriter, gatherOp.getIndex(), options);
    if (failed(indexBuffer))
      return failure();

    FailureOr<Value> dstBuffer =
        getBuffer(rewriter, gatherOp.getDst(), options);
    if (failed(dstBuffer))
      return failure();

    Value dim = gatherOp.getDim();
    Value bound = gatherOp.getBound();
    auto src_stride = gatherOp.getSrcStride();
    auto index_shape = gatherOp.getIndexShape();
    auto offsets = gatherOp.getOffsets();

    rewriter.create<GatherTOp>(gatherOp.getLoc(),
                               /*resultType*/ TypeRange{},
                               /*operands*/
                               srcBuffer, *indexBuffer, *dstBuffer, bound, dim,
                               src_stride, index_shape, offsets);

    if (gatherOp->getNumResults() > 0) {
      replaceOpWithBufferizedValues(rewriter, op, *dstBuffer);
    }

    return success();
  }
};

struct IndexPutOpInterface
    : public BufferizableOpInterface::ExternalModel<IndexPutOpInterface,
                                                    hivm::IndexPutOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    return opOperand.getOperandNumber() == 1 ||
           opOperand.getOperandNumber() == 2;
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    return opOperand.getOperandNumber() == 0; // $dst
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                      const AnalysisState &state) const {
    return {};
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto indexPutOp = cast<hivm::IndexPutOp>(op);

    auto dstBuffer = indexPutOp.getDst();

    FailureOr<Value> indexBuffer =
        getBuffer(rewriter, indexPutOp.getIndex(), options);
    if (failed(indexBuffer))
      return failure();

    FailureOr<Value> valueBuffer =
        getBuffer(rewriter, indexPutOp.getValue(), options);
    if (failed(valueBuffer))
      return failure();

    Value scatter_dim = indexPutOp.getScatterDim();
    Value bound = indexPutOp.getBound();
    auto end_offset = indexPutOp.getEndOffset();
    auto start_offset = indexPutOp.getStartOffset();
    auto dst_stride = indexPutOp.getDstStride();

    IndexPutOp newOp = rewriter.create<IndexPutOp>(
        indexPutOp.getLoc(),
        /*resultType*/ TypeRange{},
        /*operands*/
        dstBuffer, *indexBuffer, *valueBuffer, scatter_dim, bound, end_offset,
        start_offset, dst_stride);

    rewriter.replaceOp(op, newOp);

    return success();
  }
};

struct ScatterTOpInterface
    : public BufferizableOpInterface::ExternalModel<ScatterTOpInterface,
                                                    hivm::ScatterTOp> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    return opOperand.getOperandNumber() == 1 ||
           opOperand.getOperandNumber() == 2;
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    return opOperand.getOperandNumber() == 0; // $dst
  }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                      const AnalysisState &state) const {
    return {};
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    auto scatterTOp = cast<hivm::ScatterTOp>(op);

    FailureOr<Value> valueBuffer =
        getBuffer(rewriter, scatterTOp.getValue(), options);
    if (failed(valueBuffer))
      return failure();

    FailureOr<Value> indexTileBuffer =
        getBuffer(rewriter, scatterTOp.getIndexTile(), options);
    if (failed(indexTileBuffer))
      return failure();

    auto ret = rewriter.create<ScatterTOp>(
        scatterTOp.getLoc(),
        /*resultType*/ TypeRange{},
        /*operands*/
        scatterTOp.getDst(), *valueBuffer, *indexTileBuffer,
        scatterTOp.getIndexBoundary(), scatterTOp.getDim(),
        scatterTOp.getDstStride(), scatterTOp.getIndexShape(),
        scatterTOp.getOffsets());

    rewriter.replaceOp(op, ret);

    return success();
  }
};

struct HIVMMatmulMxOpInterface
    : public DstBufferizableOpInterfaceExternalModel<HIVMMatmulMxOpInterface,
                                                     hivm::MmadMxL1Op> {
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInput(&opOperand);
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const AnalysisState &state) const {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    return dpsOp.isDpsInit(&opOperand);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options) const {
    // The `tilingParams` operand might be already bufferized.
    return bufferizeDestinationStyleOpInterface(
        rewriter, cast<DestinationStyleOpInterface>(op), options,
        /*supportMixedTensorBufferMode=*/true);
  }
};

} // namespace

void mlir::hivm::registerBufferizableOpInterfaceExternalModels(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, hivm::HIVMDialect *dialect) {
    FixpipeOp::attachInterface<FixpipeOpInterface>(*ctx);
    MmadL1Op::attachInterface<MmadL1OpInterface>(*ctx);
    BatchMmadL1Op::attachInterface<BatchMmadL1OpInterface>(*ctx);
    Conv1DL1Op::attachInterface<Conv1DL1OpInterface>(*ctx);
    Conv2DL1Op::attachInterface<Conv2DL1OpInterface>(*ctx);
    Conv3DL1Op::attachInterface<Conv3DL1OpInterface>(*ctx);
    ND2NZOp::attachInterface<NDNZConversionOpInterface<ND2NZOp>>(*ctx);
    NZ2NDOp::attachInterface<NDNZConversionOpInterface<NZ2NDOp>>(*ctx);
    L12UBOp::attachInterface<HIVMCopyOrStoreOpInterface<L12UBOp>>(*ctx);
    LoadMXScaleOp::attachInterface<HIVMCopyOrStoreOpInterface<LoadMXScaleOp>>(
        *ctx);
    CopyOp::attachInterface<HIVMCopyOrStoreOpInterface<hivm::CopyOp>>(*ctx);
    CustomOp::attachInterface<HIVMCustomOpInterface<CustomOp>>(*ctx);
    CustomMacroOp::attachInterface<HIVMCustomOpInterface<CustomMacroOp>>(*ctx);
    LoadOp::attachInterface<HIVMLoadOpInterface>(*ctx);
    StoreOp::attachInterface<HIVMCopyOrStoreOpInterface<hivm::StoreOp>>(*ctx);
    MatmulOp::attachInterface<HIVMMatmulOpInterface>(*ctx);
    MixMatmulOp::attachInterface<HIVMMixMatmulOpInterface>(*ctx);
    MixGroupMatmulOp::attachInterface<HIVMMixGroupMatmulOpInterface>(*ctx);
    DebugOp::attachInterface<DebugOpInterface>(*ctx);
    VConcatOp::attachInterface<VConcatOpInterface>(*ctx);
    BitcastOp::attachInterface<BitcastOpInterface>(*ctx);
    EmbeddingGatherOp::attachInterface<EmbeddingGatherOpInterface>(*ctx);
    IndirectLoadOp::attachInterface<IndirectLoadOpInterface>(*ctx);
    StrideLoadOp::attachInterface<StrideLoadOpInterface>(*ctx);
    StrideStoreOp::attachInterface<StrideStoreOpInterface>(*ctx);
    IndirectStoreOp::attachInterface<IndirectStoreOpInterface>(*ctx);
    GatherTOp::attachInterface<GatherTOpInterface>(*ctx);
    IndexPutOp::attachInterface<IndexPutOpInterface>(*ctx);
    ScatterTOp::attachInterface<ScatterTOpInterface>(*ctx);
    MmadMxL1Op::attachInterface<HIVMMatmulMxOpInterface>(*ctx);
    // Register all HIVM Vector Ops
    VectorOpInterfaceHelper<
#define GET_OP_LIST
#include "bishengir/Dialect/HIVM/IR/HIVMVectorOps.cpp.inc"
        >::registerOpInterface(ctx);
  });
}
