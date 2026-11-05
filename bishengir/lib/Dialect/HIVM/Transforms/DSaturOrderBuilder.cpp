//===- DSaturOrderBuilder.cpp -- DSATUR placement order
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

#include "bishengir/Dialect/HIVM/Transforms/DSaturOrderBuilder.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include <algorithm>
#include <iterator>
#include <limits>
#include <tuple>

#define DEBUG_TYPE "hivm-plan-memory"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << X)

using namespace mlir;
using namespace hivm;
using namespace util;

StorageEntry *
MemPlan::DSaturOrderBuilder::build(StorageEntry *rootStorageEntry) {
  assert(rootStorageEntry && "Root StorageEntry should not be null");
  collectNodes(rootStorageEntry);
  buildNodeConflicts();
  buildGroups();
  buildGroupConflicts();
  scoreGroups();
  selectGroups();
  auto order = expandGroups();
  rootStorageEntry->mergedChildren.clear();
  StorageEntry *root = order.front();
  root->mergedChildren.append(std::next(order.begin()), order.end());
  return root;
}

void MemPlan::DSaturOrderBuilder::collectNodes(StorageEntry *rootStorageEntry) {
  DenseMap<Operation *, size_t> operationOrder;
  for (auto [index, opInfo] : llvm::enumerate(plan.linearOperation)) {
    operationOrder.try_emplace(opInfo->operation, index);
  }

  SmallVector<StorageEntry *> entries = {rootStorageEntry};
  entries.append(rootStorageEntry->mergedChildren.begin(),
                 rootStorageEntry->mergedChildren.end());
  nodes.reserve(entries.size());
  for (auto [index, entry] : llvm::enumerate(entries)) {
    uint64_t sizeBits = entry->alignedConstBits;
    int64_t firstLiveTick = std::numeric_limits<int64_t>::max();
    int64_t lastLiveTick = std::numeric_limits<int64_t>::min();
    uint64_t liveTicks = 0;
    for (auto [lo, hi] :
         entry->bufferLifeVec.timeOverlaps(entry->bufferLifeVec)) {
      firstLiveTick = std::min(firstLiveTick, lo);
      lastLiveTick = std::max(lastLiveTick, hi);
      liveTicks += static_cast<uint64_t>(hi - lo) + 1;
    }
    auto opIt = operationOrder.find(entry->bufInfo->operation);
    size_t opOrder = opIt == operationOrder.end()
                         ? std::numeric_limits<size_t>::max()
                         : opIt->second;
    uint8_t pipelineRank = getPipelineRank(entry);
    nodes.push_back({/*entry=*/entry, /*sizeBits=*/sizeBits, firstLiveTick,
                     lastLiveTick, opOrder, index,
                     /*pipelineRank=*/pipelineRank,
                     /*liveTicks=*/liveTicks});
  }

  // Canonicalize before DSATUR. The last key only distinguishes otherwise
  // equivalent entries (notably expanded multi-buffer siblings).
  llvm::sort(nodes, [](const Node &lhs, const Node &rhs) {
    if (lhs.sizeBits != rhs.sizeBits)
      return lhs.sizeBits > rhs.sizeBits;
    return std::tie(lhs.firstLiveTick, lhs.lastLiveTick, lhs.operationOrder,
                    lhs.originalIndex) <
           std::tie(rhs.firstLiveTick, rhs.lastLiveTick, rhs.operationOrder,
                    rhs.originalIndex);
  });
}

uint8_t
MemPlan::DSaturOrderBuilder::getPipelineRank(const StorageEntry *entry) const {
  // Pipeline priority: lower rank = placed earlier.
  // memoryUnique > DMA > normal > scalar. We compute it from each buffer
  // touched by this StorageEntry.
  uint8_t pipelineRank = 2; // default normal
  bool anyMemoryUnique = false;
  bool anyDma = false;
  bool anyScalar = false;
  for (const Value &buf : entry->inplaceBuffers) {
    auto bufIt = plan.bufferInfos.find(buf);
    if (bufIt == plan.bufferInfos.end())
      continue;
    if (bufIt->second.memoryUnique)
      anyMemoryUnique = true;
    if (plan.dmaFirstPipelineOpt.IsDmaBuffer(buf))
      anyDma = true;
    if (plan.dmaFirstPipelineOpt.IsScalarBuffer(buf))
      anyScalar = true;
  }
  if (anyMemoryUnique)
    pipelineRank = 0;
  else if (anyDma)
    pipelineRank = 1;
  else if (anyScalar)
    pipelineRank = 3;
  return pipelineRank;
}

void MemPlan::DSaturOrderBuilder::buildNodeConflicts() {
  const unsigned nodeCount = nodes.size();
  nodeConflictKinds.assign(nodeCount, SmallVector<uint8_t>(nodeCount, 0));
  size_t lifeEdgeCount = 0;
  size_t sameLoopPipeEdgeCount = 0;
  size_t dmaPipeEdgeCount = 0;
  for (unsigned lhs = 0; lhs < nodeCount; ++lhs) {
    for (unsigned rhs = lhs + 1; rhs < nodeCount; ++rhs) {
      uint8_t kinds = 0;
      if (nodes[lhs].entry->bufferLifeVec.intersects(
              nodes[rhs].entry->bufferLifeVec)) {
        kinds |= LIFE_CONFLICT;
        ++lifeEdgeCount;
      } else {
        if (plan.PipeConflictInSameLoop(nodes[lhs].entry, nodes[rhs].entry)) {
          kinds |= SAME_LOOP_PIPE_CONFLICT;
          ++sameLoopPipeEdgeCount;
        }
        if (plan.PipeConflict(nodes[lhs].entry, nodes[rhs].entry,
                              plan.pipeDmaConflictMap)) {
          kinds |= DMA_PIPE_CONFLICT;
          ++dmaPipeEdgeCount;
        }
      }
      nodeConflictKinds[lhs][rhs] = nodeConflictKinds[rhs][lhs] = kinds;
    }
  }
  LDBG("[DSATUR] graph nodes=" << nodeCount << " lifeEdges=" << lifeEdgeCount
                               << " sameLoopPipeEdges=" << sameLoopPipeEdgeCount
                               << " dmaPipeEdges=" << dmaPipeEdgeCount << "\n");
}

void MemPlan::DSaturOrderBuilder::buildGroups() {
  const unsigned nodeCount = nodes.size();
  // Collapse expanded multi-buffer entries into ordering groups. The actual
  // allocation remains per entry so SPEC_LEVEL_1 and rollback keep their
  // established behavior.
  DenseMap<StorageEntry *, unsigned> representativeToGroup;
  for (unsigned node = 0; node < nodeCount; ++node) {
    StorageEntry *representative = nodes[node].entry->firstBufferRelationEntry;
    if (!representative)
      representative = nodes[node].entry;
    auto [it, inserted] = representativeToGroup.try_emplace(
        representative, static_cast<unsigned>(groups.size()));
    if (inserted)
      groups.push_back(Group{{}, 0, node});
    Group &group = groups[it->second];
    group.members.push_back(node);
    group.sizeBits += nodes[node].sizeBits;
    group.stableId = std::min(group.stableId, size_t(node));
    // MultiBuffer group: liveTicks = max over members, pipelineRank = min
    // over members (so memoryUnique propagates to the whole group).
    group.liveTicks = std::max(group.liveTicks, nodes[node].liveTicks);
    group.pipelineRank = std::min(group.pipelineRank, nodes[node].pipelineRank);
  }
}

void MemPlan::DSaturOrderBuilder::buildGroupConflicts() {
  const unsigned groupCount = groups.size();
  groupConflicts.assign(groupCount, SmallVector<bool>(groupCount, false));
  groupLifeConflicts.assign(groupCount, SmallVector<bool>(groupCount, false));
  degrees.assign(groupCount, 0);
  for (unsigned lhs = 0; lhs < groupCount; ++lhs) {
    for (unsigned rhs = lhs + 1; rhs < groupCount; ++rhs) {
      bool conflict = llvm::any_of(groups[lhs].members, [&](unsigned lhsNode) {
        return llvm::any_of(groups[rhs].members, [&](unsigned rhsNode) {
          return nodeConflictKinds[lhsNode][rhsNode] != 0;
        });
      });
      groupConflicts[lhs][rhs] = groupConflicts[rhs][lhs] = conflict;
      bool lifeConflict =
          llvm::any_of(groups[lhs].members, [&](unsigned lhsNode) {
            return llvm::any_of(groups[rhs].members, [&](unsigned rhsNode) {
              return (nodeConflictKinds[lhsNode][rhsNode] & LIFE_CONFLICT) != 0;
            });
          });
      groupLifeConflicts[lhs][rhs] = groupLifeConflicts[rhs][lhs] =
          lifeConflict;

      if (conflict) {
        ++degrees[lhs];
        ++degrees[rhs];
      }
    }
  }
}

void MemPlan::DSaturOrderBuilder::scoreGroups() {
  const unsigned nodeCount = nodes.size();
  const unsigned groupCount = groups.size();
  // Static group metrics. conflictPressureBits measures pairwise memory
  // pressure without allowing a tiny node to inherit a large neighbor's full
  // size. reuseCandidateCount approximates address flexibility by the number
  // of groups without a lifetime conflict.
  for (unsigned groupIndex = 0; groupIndex < groupCount; ++groupIndex) {
    for (unsigned other = 0; other < groupCount; ++other) {
      if (groupIndex == other)
        continue;
      if (groupConflicts[groupIndex][other]) {
        uint64_t neighborBits =
            std::min(groups[groupIndex].sizeBits, groups[other].sizeBits);
        if (std::numeric_limits<uint64_t>::max() -
                groups[groupIndex].conflictPressureBits <
            neighborBits)
          groups[groupIndex].conflictPressureBits =
              std::numeric_limits<uint64_t>::max();
        else
          groups[groupIndex].conflictPressureBits += neighborBits;
      }
      if (!groupLifeConflicts[groupIndex][other])
        ++groups[groupIndex].reuseCandidateCount;
    }
  }

  LDBG("[DSATUR-Score] nodeCount=" << nodeCount << " groupCount=" << groupCount
                                   << "\n");
  for (unsigned groupIndex = 0; groupIndex < groupCount; ++groupIndex) {
    LDBG("[DSATUR-Score] group="
         << groupIndex << " groupBits=" << groups[groupIndex].sizeBits
         << " weightedConflictBits=" << groups[groupIndex].conflictPressureBits
         << " reuseCandidateCount=" << groups[groupIndex].reuseCandidateCount
         << " liveTicks=" << groups[groupIndex].liveTicks
         << " pipelineRank=" << (unsigned)groups[groupIndex].pipelineRank
         << " degree=" << degrees[groupIndex]
         << " canonicalIndex=" << groups[groupIndex].stableId << "\n");
  }
}

bool MemPlan::DSaturOrderBuilder::isHigherPriority(
    unsigned candidate, unsigned saturation, unsigned selected,
    unsigned selectedSaturation) const {
  if (selected == groups.size())
    return true;
  const Group &lhs = groups[candidate];
  const Group &rhs = groups[selected];
  // Swapped operands make reuse count, pipeline rank and stable ID ascend.
  return std::tie(saturation, lhs.conflictPressureBits, lhs.sizeBits,
                  rhs.reuseCandidateCount, lhs.liveTicks, rhs.pipelineRank,
                  degrees[candidate], rhs.stableId) >
         std::tie(selectedSaturation, rhs.conflictPressureBits, rhs.sizeBits,
                  lhs.reuseCandidateCount, rhs.liveTicks, lhs.pipelineRank,
                  degrees[selected], lhs.stableId);
}

void MemPlan::DSaturOrderBuilder::selectGroups() {
  const unsigned groupCount = groups.size();
  groupColors.assign(groupCount, -1);
  orderedGroups.reserve(groupCount);
  for (unsigned placedCount = 0; placedCount < groupCount; ++placedCount) {
    unsigned selected = groupCount;
    unsigned selectedSaturation = 0;
    for (unsigned candidate = 0; candidate < groupCount; ++candidate) {
      if (groupColors[candidate] >= 0)
        continue;
      llvm::SmallDenseSet<int, 8> neighborColors;
      for (unsigned neighbor = 0; neighbor < groupCount; ++neighbor) {
        if (groupConflicts[candidate][neighbor] && groupColors[neighbor] >= 0)
          neighborColors.insert(groupColors[neighbor]);
      }
      unsigned saturation = neighborColors.size();
      bool better =
          isHigherPriority(candidate, saturation, selected, selectedSaturation);
      if (better) {
        selected = candidate;
        selectedSaturation = saturation;
      }
    }
    assert(selected < groupCount && "DSATUR must select an unplaced group");
    llvm::SmallDenseSet<int, 8> unavailableColors;
    for (unsigned neighbor = 0; neighbor < groupCount; ++neighbor) {
      if (groupConflicts[selected][neighbor] && groupColors[neighbor] >= 0)
        unavailableColors.insert(groupColors[neighbor]);
    }
    int color = 0;
    while (unavailableColors.contains(color))
      ++color;
    groupColors[selected] = color;
    orderedGroups.push_back(selected);
    LDBG("[DSATUR-Select] step="
         << placedCount << " group=" << selected
         << " saturation=" << selectedSaturation
         << " weightedConflictBits=" << groups[selected].conflictPressureBits
         << " groupBits=" << groups[selected].sizeBits
         << " reuseCandidateCount=" << groups[selected].reuseCandidateCount
         << " liveTicks=" << groups[selected].liveTicks
         << " pipelineRank=" << (unsigned)groups[selected].pipelineRank
         << " degree=" << degrees[selected] << " stableId="
         << groups[selected].stableId << " color=" << color << "\n");
  }
}

SmallVector<StorageEntry *> MemPlan::DSaturOrderBuilder::expandGroups() {
  SmallVector<StorageEntry *> order;
  order.reserve(nodes.size());
  for (unsigned groupIndex : orderedGroups) {
    llvm::sort(groups[groupIndex].members);
    for (unsigned member : groups[groupIndex].members)
      order.push_back(nodes[member].entry);
  }
  return order;
}
