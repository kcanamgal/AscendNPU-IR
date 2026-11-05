//===- LocalInplacePlanner.h -- Local inplace selection
//----------------------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

#ifndef BISHENGIR_DIALECT_HIVM_TRANSFORMS_LOCALINPLACEPLANNER_H
#define BISHENGIR_DIALECT_HIVM_TRANSFORMS_LOCALINPLACEPLANNER_H

#include "bishengir/Dialect/HIVM/Transforms/PlanMemory.h"

namespace mlir {
namespace hivm {

struct MemPlan::LocalInplacePlanner {
  explicit LocalInplacePlanner(MemPlan &plan) : plan(plan) {}

  struct InplaceCandidate {
    Value gen;
    Value kill;
    StorageEntry *genEntry;
    StorageEntry *killEntry;
    size_t genStableId;
    size_t killStableId;
    uint64_t genBits;
    uint64_t killBits;
    uint64_t mergedSizeBits;
    BufferLifeVec mergedLife;
    SmallVector<int64_t> liveBitsDeltas;
    size_t scopeTimelineIndex;
  };
  struct ScopeTimeline {
    hivm::AddressSpace scope;
    uint64_t capacityBits;
    SmallVector<int64_t> times;
    SmallVector<int64_t> baselineLiveBits;
  };
  struct MergeChoice {
    SmallVector<unsigned> selected;
    uint64_t overflowBits{0};
    uint64_t addedConflictBits{0};
    uint64_t sizeMismatchBits{0};
    uint64_t savedBits{0};
  };

  static constexpr size_t kMaxLocalStates = 4096;
  static constexpr size_t kMaxShortlist = 16;

  MemPlan &plan;
  DenseMap<const StorageEntry *, size_t> stableIds;
  SmallVector<InplaceCandidate> candidates;
  SmallVector<SmallVector<unsigned>> candidateIndicesByGen;
  SmallVector<ScopeTimeline> timelines;

  void run();

  SmallVector<SmallVector<ValuePair>>
  collectPairsByOperation(ArrayRef<ValuePair> optionalPairs);

  void planOperation(size_t operationIndex, ArrayRef<ValuePair> pairs);

  void collectCandidates(ArrayRef<ValuePair> pairs);

  void buildMatchingOptions();

  void buildTimelines();

  void buildScopeTimeline(ScopeTimeline &timeline) const;

  void buildCandidateLiveBitsDeltas(InplaceCandidate &candidate) const;

  static bool isLive(const BufferLifeVec &life, int64_t time);

  static uint64_t saturatingAdd(uint64_t lhs, uint64_t rhs);

  uint64_t conflictWeight(const BufferLifeVec &lhsLife, uint64_t lhsBits,
                          const BufferLifeVec &rhsLife, uint64_t rhsBits) const;

  MergeChoice scoreChoice(ArrayRef<unsigned> selected) const;

  void scoreOverflow(ArrayRef<unsigned> selected, MergeChoice &result) const;

  void scoreUnmergedConflicts(ArrayRef<unsigned> selected,
                              const DenseSet<const StorageEntry *> &endpoints,
                              MergeChoice &result) const;

  void scoreMergedConflicts(ArrayRef<unsigned> selected,
                            MergeChoice &result) const;

  static bool isBetterChoice(const MergeChoice &lhs, const MergeChoice &rhs);

  SmallVector<MergeChoice> enumerateChoices(size_t &explored) const;

  static SmallVector<const MergeChoice *>
  shortlistChoices(ArrayRef<MergeChoice> evaluated);
};

} // namespace hivm
} // namespace mlir

#endif // BISHENGIR_DIALECT_HIVM_TRANSFORMS_LOCALINPLACEPLANNER_H
