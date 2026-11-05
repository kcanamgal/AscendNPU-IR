//===- DSaturOrderBuilder.h -- DSATUR placement order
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

#ifndef BISHENGIR_DIALECT_HIVM_TRANSFORMS_DSATURORDERBUILDER_H
#define BISHENGIR_DIALECT_HIVM_TRANSFORMS_DSATURORDERBUILDER_H

#include "bishengir/Dialect/HIVM/Transforms/PlanMemory.h"

namespace mlir::hivm {

struct MemPlan::DSaturOrderBuilder {
  explicit DSaturOrderBuilder(MemPlan &plan) : plan(plan) {}

  /// Order existing UB entries. The address allocator still places each entry.
  StorageEntry *build(StorageEntry *rootStorageEntry);

private:
  struct Node {
    StorageEntry *entry;
    uint64_t sizeBits;
    int64_t firstLiveTick;
    int64_t lastLiveTick;
    size_t operationOrder;
    size_t originalIndex;
    /// Pipeline priority: 0=memoryUnique, 1=DMA, 2=normal, 3=scalar.
    /// Lower is placed earlier in the DSATUR order.
    uint8_t pipelineRank{2};
    /// Number of ticks covered by this node's lifetime intervals.
    uint64_t liveTicks{0};
  };
  struct Group {
    SmallVector<unsigned> members;
    uint64_t sizeBits{0};
    size_t stableId{0};
    /// Sum of min(selfBits, neighborBits) over conflicting neighbors.
    uint64_t conflictPressureBits{0};
    /// Number of groups without a lifetime conflict. Lower means scarcer reuse
    /// opportunities and therefore higher priority.
    uint64_t reuseCandidateCount{0};
    /// Maximum covered lifetime ticks over members.
    uint64_t liveTicks{0};
    /// Min pipeline rank over members (lower is higher priority).
    uint8_t pipelineRank{3};
  };

  enum ConflictKind : uint8_t {
    LIFE_CONFLICT = 1U << 0,
    SAME_LOOP_PIPE_CONFLICT = 1U << 1,
    DMA_PIPE_CONFLICT = 1U << 2,
  };

  MemPlan &plan;
  SmallVector<Node> nodes;
  SmallVector<Group> groups;
  SmallVector<SmallVector<uint8_t>> nodeConflictKinds;
  SmallVector<SmallVector<bool>> groupConflicts;
  SmallVector<SmallVector<bool>> groupLifeConflicts;
  SmallVector<unsigned> degrees;
  SmallVector<int> groupColors;
  SmallVector<unsigned> orderedGroups;

  void collectNodes(StorageEntry *rootStorageEntry);
  uint8_t getPipelineRank(const StorageEntry *entry) const;
  void buildNodeConflicts();
  void buildGroups();
  void buildGroupConflicts();
  void scoreGroups();
  bool isHigherPriority(unsigned candidate, unsigned saturation,
                        unsigned selected, unsigned selectedSaturation) const;
  void selectGroups();
  SmallVector<StorageEntry *> expandGroups();
};

} // namespace mlir::hivm

#endif // BISHENGIR_DIALECT_HIVM_TRANSFORMS_DSATURORDERBUILDER_H
