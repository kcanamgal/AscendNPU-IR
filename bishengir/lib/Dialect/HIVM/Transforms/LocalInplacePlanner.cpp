//===- LocalInplacePlanner.cpp -- Local inplace selection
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

#include "bishengir/Dialect/HIVM/Transforms/LocalInplacePlanner.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include <algorithm>
#include <tuple>
#define DEBUG_TYPE "hivm-plan-memory"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << X)
using namespace mlir;
using namespace hivm;
using namespace util;
namespace {
/// One key in a lexicographic planning priority, without negating unsigned
/// sizes or stable IDs to express descending order.
struct PlanningPriorityCriterion {
  uint64_t lhs;
  uint64_t rhs;
  bool preferLarger;

  static PlanningPriorityCriterion largerFirst(uint64_t lhs, uint64_t rhs) {
    return {lhs, rhs, true};
  }

  static PlanningPriorityCriterion smallerFirst(uint64_t lhs, uint64_t rhs) {
    return {lhs, rhs, false};
  }
};

/// Return no decision when every key ties, so the caller can apply its final
/// non-numeric tie-breaker (for example, a sequence of selected candidates).
std::optional<bool>
comparePlanningPriority(ArrayRef<PlanningPriorityCriterion> criteria) {
  for (const auto &criterion : criteria) {
    if (criterion.lhs == criterion.rhs)
      continue;
    return criterion.preferLarger ? criterion.lhs > criterion.rhs
                                  : criterion.lhs < criterion.rhs;
  }
  return std::nullopt;
}

} // namespace

SmallVector<ValuePair> MemPlan::GenerateAllCandidateInplaceList() {
  SmallVector<ValuePair> inplaceList;
  DenseMap<Operation *, bool> hasTouchOp;
  for (auto &operationSeq : linearOperation) {
    auto it = genKillMap.find(operationSeq.get());
    if (it == genKillMap.end())
      continue;
    if (hasTouchOp[operationSeq->operation]) {
      continue;
    }
    Operation *op = it->first->operation;
    SmallVector<Value> sortedGen(it->second.gen.begin(), it->second.gen.end());
    llvm::stable_sort(sortedGen, [&](Value a, Value b) {
      return bufferInfos.find(a)->second.constBits >
             bufferInfos.find(b)->second.constBits;
    });

    for (const Value &genBuffer : sortedGen) {
      auto *genBufferIter = bufferInfos.find(genBuffer);
      assert(genBufferIter != bufferInfos.end() &&
             "genBuffer should be find in bufferInfos");
      if (genBufferIter->second.bufferScope != AddressSpace::UB ||
          genBufferIter->second.ignoreInplace ||
          genBufferIter->second.memoryUnique) {
        continue;
      }
      for (const Value &killBuffer : it->second.kill) {
        auto *killBufferIter = bufferInfos.find(killBuffer);
        assert(killBufferIter != bufferInfos.end() &&
               "killBuffer should be find in bufferInfos");
        if (killBufferIter->second.bufferScope != AddressSpace::UB ||
            killBufferIter->second.ignoreInplace ||
            killBufferIter->second.memoryUnique) {
          continue;
        }
        if (genBuffer == killBuffer) {
          continue;
        }

        int64_t genBits = genBufferIter->second.constBits;
        int64_t killBits = killBufferIter->second.constBits;
        if (killBits < genBits) {
          continue;
        }

        if (IsInplaceReusableOp(op, genBuffer, killBuffer)) {
          bool stallPipe = IsInplaceStallPipeline(op, genBuffer, killBuffer);
          if (!stallPipe) {
            reachableMap.unite(genBuffer, killBuffer);
            inplaceList.emplace_back(genBuffer, killBuffer);
            continue;
          }
        }
      }
    }
    // Nodes in inplace are only processed once.
    hasTouchOp[operationSeq->operation] = true;
  }
  return inplaceList;
}

void MemPlan::LocalInplacePlanner::run() {
  SmallVector<ValuePair> optionalPairs = plan.GenerateAllCandidateInplaceList();
  plan.MergeInplacePairs(plan.GenerateInplaceList(/*skipUB=*/true));
  for (auto [index, entry] : llvm::enumerate(plan.StorageEntryVec))
    stableIds.try_emplace(entry.get(), index);
  auto pairsByOperation = collectPairsByOperation(optionalPairs);
  for (auto [operationIndex, pairs] : llvm::enumerate(pairsByOperation))
    if (!pairs.empty())
      planOperation(operationIndex, pairs);
}

SmallVector<SmallVector<ValuePair>>
MemPlan::LocalInplacePlanner::collectPairsByOperation(
    ArrayRef<ValuePair> optionalPairs) {
  SmallVector<SmallVector<ValuePair>> pairsByOperation(
      plan.linearOperation.size());
  for (const ValuePair &pair : optionalPairs) {
    for (auto [index, opInfo] : llvm::enumerate(plan.linearOperation)) {
      auto it = plan.genKillMap.find(opInfo.get());
      if (it == plan.genKillMap.end())
        continue;
      if (llvm::is_contained(it->second.gen, pair.first) &&
          llvm::is_contained(it->second.kill, pair.second)) {
        pairsByOperation[index].push_back(pair);
        break;
      }
    }
  }

  return pairsByOperation;
}

void MemPlan::LocalInplacePlanner::planOperation(size_t operationIndex,
                                                 ArrayRef<ValuePair> pairs) {
  collectCandidates(pairs);
  if (candidates.empty())
    return;
  buildMatchingOptions();
  buildTimelines();
  size_t explored = 0;
  SmallVector<MergeChoice> evaluated = enumerateChoices(explored);
  SmallVector<const MergeChoice *> shortlist = shortlistChoices(evaluated);
  assert(!shortlist.empty() && "no local inplace choice");
  const MergeChoice *best = *llvm::min_element(
      shortlist, [&](const MergeChoice *lhs, const MergeChoice *rhs) {
        return isBetterChoice(*lhs, *rhs);
      });
  SmallVector<ValuePair> selectedPairs;
  for (unsigned index : best->selected) {
    const InplaceCandidate &candidate = candidates[index];
    selectedPairs.emplace_back(candidate.gen, candidate.kill);
    plan.reachableMap.unite(candidate.gen, candidate.kill);
  }
  LDBG("[LocalInplace] op="
       << operationIndex << " candidates=" << candidates.size()
       << " explored=" << explored << " shortlisted=" << shortlist.size()
       << " selected=" << selectedPairs.size() << " overflow="
       << best->overflowBits << " addedConflict=" << best->addedConflictBits
       << " sizeMismatch=" << best->sizeMismatchBits
       << " savedSize=" << best->savedBits << "\n");
  plan.MergeInplacePairs(selectedPairs);
}

void MemPlan::LocalInplacePlanner::collectCandidates(
    ArrayRef<ValuePair> pairs) {
  candidates.clear();
  DenseSet<StorageEntryIdPair> seenEntries;
  for (const auto &[gen, kill] : pairs) {
    auto genIt = plan.buffer2storageEntry.find(gen);
    auto killIt = plan.buffer2storageEntry.find(kill);
    if (genIt == plan.buffer2storageEntry.end() ||
        killIt == plan.buffer2storageEntry.end())
      continue;
    StorageEntry *genEntry = genIt->second;
    StorageEntry *killEntry = killIt->second;
    if (!genEntry || !killEntry || genEntry == killEntry ||
        genEntry->bufInfo->bufferScope != killEntry->bufInfo->bufferScope ||
        !seenEntries.insert({genEntry->memoId, killEntry->memoId}).second)
      continue;

    const auto [align, capacityBits] =
        plan.GetBufferSpaceInfo(genEntry->bufInfo->bufferScope);
    (void)capacityBits;
    uint64_t genBits =
        AlignUp(static_cast<uint64_t>(genEntry->bufInfo->constBits), align);
    uint64_t killBits =
        AlignUp(static_cast<uint64_t>(killEntry->bufInfo->constBits), align);
    // MergeInplacePairs keeps the kill entry's size. Do not contract an
    // already-merged gen entry into a smaller kill entry.
    if (genBits > killBits)
      continue;
    BufferLifeVec mergedLife = genEntry->bufferLifeVec;
    mergedLife.append(killEntry->bufferLifeVec);
    candidates.push_back({gen,
                          kill,
                          genEntry,
                          killEntry,
                          stableIds.lookup(genEntry),
                          stableIds.lookup(killEntry),
                          genBits,
                          killBits,
                          killBits,
                          std::move(mergedLife),
                          {},
                          0});
  }
  llvm::sort(candidates,
             [](const InplaceCandidate &lhs, const InplaceCandidate &rhs) {
               return std::tie(lhs.genStableId, lhs.killStableId) <
                      std::tie(rhs.genStableId, rhs.killStableId);
             });
}

void MemPlan::LocalInplacePlanner::buildMatchingOptions() {
  // An operation may have several output buffers. Branch once per gen SE,
  // not once per possible edge, to enumerate only legal matchings.
  SmallVector<StorageEntry *> genEntries;
  candidateIndicesByGen.clear();
  for (auto [index, candidate] : llvm::enumerate(candidates)) {
    auto found = llvm::find(genEntries, candidate.genEntry);
    if (found == genEntries.end()) {
      genEntries.push_back(candidate.genEntry);
      candidateIndicesByGen.emplace_back();
      found = std::prev(genEntries.end());
    }
    candidateIndicesByGen[std::distance(genEntries.begin(), found)].push_back(
        index);
  }
}

void MemPlan::LocalInplacePlanner::buildTimelines() {
  timelines.clear();
  DenseMap<hivm::AddressSpace, size_t> scopeToTimeline;
  for (InplaceCandidate &candidate : candidates) {
    auto scope = candidate.genEntry->bufInfo->bufferScope;
    auto [it, inserted] = scopeToTimeline.try_emplace(scope, timelines.size());
    if (inserted)
      timelines.push_back(
          {scope, plan.GetBufferSpaceInfo(scope).second, {}, {}});
    candidate.scopeTimelineIndex = it->second;
  }
  for (ScopeTimeline &timeline : timelines)
    buildScopeTimeline(timeline);
  for (InplaceCandidate &candidate : candidates)
    buildCandidateLiveBitsDeltas(candidate);
}

void MemPlan::LocalInplacePlanner::buildScopeTimeline(
    ScopeTimeline &timeline) const {
  SmallVector<std::pair<int64_t, int64_t>> events;
  for (const auto &owner : plan.StorageEntryVec) {
    const StorageEntry *entry = owner.get();
    if (entry->bufInfo->bufferScope != timeline.scope)
      continue;
    const auto [align, capacityBits] = plan.GetBufferSpaceInfo(timeline.scope);
    (void)capacityBits;
    int64_t bits = static_cast<int64_t>(
        AlignUp(static_cast<uint64_t>(entry->bufInfo->constBits), align) *
        entry->multiBufferNum);
    // Count each merged live interval once, not each endpoint buffer.
    for (const auto &[start, end] :
         entry->bufferLifeVec.timeOverlaps(entry->bufferLifeVec)) {
      events.emplace_back(start, bits);
      events.emplace_back(end + 1, -bits);
    }
  }
  llvm::sort(events, [](const auto &lhs, const auto &rhs) {
    return lhs.first < rhs.first;
  });
  int64_t running = 0;
  for (size_t i = 0; i < events.size();) {
    int64_t time = events[i].first;
    do {
      running += events[i].second;
      ++i;
    } while (i < events.size() && events[i].first == time);
    timeline.times.push_back(time);
    timeline.baselineLiveBits.push_back(running);
  }
}

void MemPlan::LocalInplacePlanner::buildCandidateLiveBitsDeltas(
    InplaceCandidate &candidate) const {
  const ScopeTimeline &timeline = timelines[candidate.scopeTimelineIndex];
  for (int64_t time : timeline.times) {
    int64_t before =
        (isLive(candidate.genEntry->bufferLifeVec, time)
             ? static_cast<int64_t>(candidate.genBits *
                                    candidate.genEntry->multiBufferNum)
             : 0) +
        (isLive(candidate.killEntry->bufferLifeVec, time)
             ? static_cast<int64_t>(candidate.killBits *
                                    candidate.killEntry->multiBufferNum)
             : 0);
    int64_t after = isLive(candidate.mergedLife, time)
                        ? static_cast<int64_t>(
                              candidate.mergedSizeBits *
                              std::max(candidate.genEntry->multiBufferNum,
                                       candidate.killEntry->multiBufferNum))
                        : 0;
    candidate.liveBitsDeltas.push_back(after - before);
  }
}

bool MemPlan::LocalInplacePlanner::isLive(const BufferLifeVec &life,
                                          int64_t time) {
  return llvm::any_of(life.timeOverlaps(life), [time](const auto &interval) {
    return interval.first <= time && time <= interval.second;
  });
}

uint64_t MemPlan::LocalInplacePlanner::saturatingAdd(uint64_t lhs,
                                                     uint64_t rhs) {
  return std::numeric_limits<uint64_t>::max() - lhs < rhs
             ? std::numeric_limits<uint64_t>::max()
             : lhs + rhs;
}

uint64_t MemPlan::LocalInplacePlanner::conflictWeight(
    const BufferLifeVec &lhsLife, uint64_t lhsBits,
    const BufferLifeVec &rhsLife, uint64_t rhsBits) const {
  return lhsLife.intersects(rhsLife) ? std::min(lhsBits, rhsBits) : 0;
}

MemPlan::LocalInplacePlanner::MergeChoice
MemPlan::LocalInplacePlanner::scoreChoice(ArrayRef<unsigned> selected) const {
  MergeChoice result;
  result.selected.append(selected.begin(), selected.end());
  DenseSet<const StorageEntry *> endpoints;
  for (unsigned index : selected) {
    const InplaceCandidate &candidate = candidates[index];
    endpoints.insert(candidate.genEntry);
    endpoints.insert(candidate.killEntry);
    result.sizeMismatchBits = saturatingAdd(
        result.sizeMismatchBits, candidate.killBits - candidate.genBits);
    // An inplace merge retains the larger multi-buffer depth. Count the
    // total SE capacity removed, not just the gen buffer's single slot.
    uint64_t beforeCapacity =
        candidate.genBits * candidate.genEntry->multiBufferNum +
        candidate.killBits * candidate.killEntry->multiBufferNum;
    uint64_t afterCapacity = candidate.mergedSizeBits *
                             std::max(candidate.genEntry->multiBufferNum,
                                      candidate.killEntry->multiBufferNum);
    if (beforeCapacity > afterCapacity)
      result.savedBits =
          saturatingAdd(result.savedBits, beforeCapacity - afterCapacity);
  }

  scoreOverflow(selected, result);
  scoreUnmergedConflicts(selected, endpoints, result);
  scoreMergedConflicts(selected, result);
  return result;
}

void MemPlan::LocalInplacePlanner::scoreOverflow(ArrayRef<unsigned> selected,
                                                 MergeChoice &result) const {
  // Capacity is a lower-bound estimate from the current live SEs. Values
  // below capacity are all equivalent; never prune an intermediate
  // choice.
  for (auto [scopeTimelineIndex, timeline] : llvm::enumerate(timelines)) {
    for (auto [tick, baselineLiveBits] :
         llvm::enumerate(timeline.baselineLiveBits)) {
      int64_t pressure = baselineLiveBits;
      for (unsigned index : selected) {
        const InplaceCandidate &candidate = candidates[index];
        if (candidate.scopeTimelineIndex == scopeTimelineIndex)
          pressure += candidate.liveBitsDeltas[tick];
      }
      if (pressure > 0 &&
          static_cast<uint64_t>(pressure) > timeline.capacityBits)
        result.overflowBits =
            std::max(result.overflowBits,
                     static_cast<uint64_t>(pressure) - timeline.capacityBits);
    }
  }
}

void MemPlan::LocalInplacePlanner::scoreUnmergedConflicts(
    ArrayRef<unsigned> selected,
    const DenseSet<const StorageEntry *> &endpoints,
    MergeChoice &result) const {
  // Rebuild only edges incident to a merged group. Count positive edge
  // growth; never subtract it from saved SE size.
  for (unsigned index : selected) {
    const InplaceCandidate &candidate = candidates[index];
    auto scope = candidate.genEntry->bufInfo->bufferScope;
    size_t align = plan.GetBufferSpaceInfo(scope).first;
    for (const auto &owner : plan.StorageEntryVec) {
      const StorageEntry *other = owner.get();
      if (endpoints.contains(other) || other->bufInfo->bufferScope != scope)
        continue;
      uint64_t otherBits =
          AlignUp(static_cast<uint64_t>(other->bufInfo->constBits), align);
      uint64_t before =
          conflictWeight(candidate.genEntry->bufferLifeVec, candidate.genBits,
                         other->bufferLifeVec, otherBits);
      before = saturatingAdd(before,
                             conflictWeight(candidate.killEntry->bufferLifeVec,
                                            candidate.killBits,
                                            other->bufferLifeVec, otherBits));
      uint64_t after =
          conflictWeight(candidate.mergedLife, candidate.mergedSizeBits,
                         other->bufferLifeVec, otherBits);
      if (after > before)
        result.addedConflictBits =
            saturatingAdd(result.addedConflictBits, after - before);
    }
  }
}

void MemPlan::LocalInplacePlanner::scoreMergedConflicts(
    ArrayRef<unsigned> selected, MergeChoice &result) const {
  for (size_t i = 0; i < selected.size(); ++i) {
    const InplaceCandidate &lhs = candidates[selected[i]];
    for (size_t j = i + 1; j < selected.size(); ++j) {
      const InplaceCandidate &rhs = candidates[selected[j]];
      if (lhs.genEntry->bufInfo->bufferScope !=
          rhs.genEntry->bufInfo->bufferScope)
        continue;
      uint64_t before = 0;
      const StorageEntry *lhsEntries[] = {lhs.genEntry, lhs.killEntry};
      const StorageEntry *rhsEntries[] = {rhs.genEntry, rhs.killEntry};
      for (unsigned a = 0; a < 2; ++a)
        for (unsigned b = 0; b < 2; ++b)
          before = saturatingAdd(
              before, conflictWeight(lhsEntries[a]->bufferLifeVec,
                                     a == 0 ? lhs.genBits : lhs.killBits,
                                     rhsEntries[b]->bufferLifeVec,
                                     b == 0 ? rhs.genBits : rhs.killBits));
      uint64_t after = conflictWeight(lhs.mergedLife, lhs.mergedSizeBits,
                                      rhs.mergedLife, rhs.mergedSizeBits);
      if (after > before)
        result.addedConflictBits =
            saturatingAdd(result.addedConflictBits, after - before);
    }
  }
}

bool MemPlan::LocalInplacePlanner::isBetterChoice(const MergeChoice &lhs,
                                                  const MergeChoice &rhs) {
  using Criterion = PlanningPriorityCriterion;
  if (auto decision = comparePlanningPriority({
          Criterion::smallerFirst(lhs.overflowBits, rhs.overflowBits),
          Criterion::smallerFirst(lhs.addedConflictBits, rhs.addedConflictBits),
          Criterion::smallerFirst(lhs.sizeMismatchBits, rhs.sizeMismatchBits),
          Criterion::largerFirst(lhs.savedBits, rhs.savedBits),
      }))
    return *decision;
  return std::lexicographical_compare(lhs.selected.begin(), lhs.selected.end(),
                                      rhs.selected.begin(), rhs.selected.end());
}

SmallVector<MemPlan::LocalInplacePlanner::MergeChoice>
MemPlan::LocalInplacePlanner::enumerateChoices(size_t &explored) const {
  SmallVector<MergeChoice> evaluated;
  SmallVector<unsigned> selected;
  DenseSet<const StorageEntry *> usedEntries;
  std::function<void(size_t)> enumerate = [&](size_t genIndex) {
    if (explored >= kMaxLocalStates)
      return;
    if (genIndex == candidateIndicesByGen.size()) {
      evaluated.push_back(scoreChoice(selected));
      ++explored;
      return;
    }
    for (unsigned candidateIndex : candidateIndicesByGen[genIndex]) {
      const InplaceCandidate &candidate = candidates[candidateIndex];
      if (usedEntries.contains(candidate.genEntry) ||
          usedEntries.contains(candidate.killEntry))
        continue;
      usedEntries.insert(candidate.genEntry);
      usedEntries.insert(candidate.killEntry);
      selected.push_back(candidateIndex);
      enumerate(genIndex + 1);
      selected.pop_back();
      usedEntries.erase(candidate.genEntry);
      usedEntries.erase(candidate.killEntry);
    }
    enumerate(genIndex + 1); // Do not merge this gen.
  };
  enumerate(0);
  // In a budget-limited search, preserve the no-merge alternative as well.
  if (llvm::none_of(evaluated, [](const MergeChoice &choice) {
        return choice.selected.empty();
      }))
    evaluated.push_back(scoreChoice({}));

  return evaluated;
}

SmallVector<const MemPlan::LocalInplacePlanner::MergeChoice *>
MemPlan::LocalInplacePlanner::shortlistChoices(
    ArrayRef<MergeChoice> evaluated) {
  SmallVector<size_t> availableLevels;
  for (const MergeChoice &choice : evaluated) {
    size_t k = choice.selected.size();
    if (k && !llvm::is_contained(availableLevels, k))
      availableLevels.push_back(k);
  }
  llvm::sort(availableLevels);
  SmallVector<size_t> levels;
  if (availableLevels.size() <= 5) {
    levels = availableLevels;
  } else {
    for (size_t i = 0; i < 5; ++i) {
      size_t level = availableLevels[i * (availableLevels.size() - 1) / 4];
      if (!llvm::is_contained(levels, level))
        levels.push_back(level);
    }
  }

  SmallVector<const MergeChoice *> shortlist;
  auto addChoice = [&](const MergeChoice *choice) {
    if (choice && !llvm::is_contained(shortlist, choice))
      shortlist.push_back(choice);
  };
  for (const MergeChoice &choice : evaluated)
    if (choice.selected.empty()) {
      addChoice(&choice);
      break;
    }
  for (size_t level : levels) {
    SmallVector<const MergeChoice *> layer;
    for (const MergeChoice &choice : evaluated)
      if (choice.selected.size() == level)
        layer.push_back(&choice);
    if (layer.empty())
      continue;
    addChoice(*llvm::min_element(
        layer, [&](const MergeChoice *lhs, const MergeChoice *rhs) {
          if (lhs->overflowBits != rhs->overflowBits)
            return lhs->overflowBits < rhs->overflowBits;
          return isBetterChoice(*lhs, *rhs);
        }));
    addChoice(*llvm::min_element(
        layer, [&](const MergeChoice *lhs, const MergeChoice *rhs) {
          if (lhs->addedConflictBits != rhs->addedConflictBits)
            return lhs->addedConflictBits < rhs->addedConflictBits;
          return isBetterChoice(*lhs, *rhs);
        }));
    addChoice(*llvm::max_element(
        layer, [&](const MergeChoice *lhs, const MergeChoice *rhs) {
          if (lhs->savedBits != rhs->savedBits)
            return lhs->savedBits < rhs->savedBits;
          return isBetterChoice(*rhs, *lhs);
        }));
    llvm::sort(layer, [&](const MergeChoice *lhs, const MergeChoice *rhs) {
      return isBetterChoice(*lhs, *rhs);
    });
    for (const MergeChoice *choice : layer) {
      size_t inLayer =
          llvm::count_if(shortlist, [level](const MergeChoice *item) {
            return item->selected.size() == level;
          });
      if (inLayer >= 3 || shortlist.size() >= kMaxShortlist)
        break;
      addChoice(choice);
    }
  }

  return shortlist;
}
