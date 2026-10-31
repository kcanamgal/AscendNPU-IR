# EnableStrideAlign 的 propagate-failure 兜底会把一块 buffer 拆成多块，切断数据流

> 复现与定位日期：2026-10-31
> 代码基线：`origin/master` = `178a45120`；本文所有行号取自 `origin/master`。
> 实测用的 `bishengir-opt` 由 `b584cad02` 构建，该 commit 与 `origin/master` 在
> `bishengir/lib/Dialect/HIVM/Transforms/AlignBuffer/` 目录上**零 diff**
> （`git diff b584cad02 origin/master -- <该目录>` 无输出），故结论对当前 master 成立。

---

## 1. 一句话结论

`hivm-enable-stride-align` 把被标记的 alloc 换成「加宽 alloc + subview」之后，对**无法把对齐类型
传播下去**的 use 走 `handlePropagateFailure` 兜底，而这个兜底**为每一个失败 use 各建一块新的
dense buffer**。于是源程序里本来是同一块 buffer 的若干个 use，在 inject 之后变成了若干块**互不
相干的内存**。任何「经这块 buffer 从 a 流到 c」的数据流都会被切断：

* `a` 的数据写进了 mirror #1，之后**再没有任何人读它**（死写）；
* `c` 的数据来自 mirror #2，而 mirror #2 是从**从头到尾没被写过**的加宽 buffer 拷来的（未初始化）。

两者都可以在 inject 后的 IR 文本上机械核对，见 §6.3。

**编译不报错、IR 过 verifier、pass 返回 success** —— 因为每块 mirror 都保留了原始的
非 strided 类型，`arith.select` / `scf.if` / `hivm.hir.copy` 的类型全部自洽。所以这是一个
**静默的数值错误**，不是编译失败。

---

## 2. 影响范围

* 触发条件**不限于 `arith.select`**。只要被对齐的 buffer 有「对齐类型传不下去」的 use，并且
  这些 use 之间存在经该 buffer 的数据流，就会出错。实测三个形态都复现（§8）。
* 和具体 element type 无关（本文用 `i1` 是为了对齐客户用例；`f32`/`bf16` 同理）。
* 和 `arch` 无关（本文用 `Ascend950PR_9579`；membase 走同一条 `handlePropagateFailure`）。
* 已知的现网触发场景：`test__prefill_bnsd_score_attn_kernel`
  （`b1_tq2048_ih4_kch2_d128_bsq16_bsk128_s2048`，16×128×i1 的 mask buffer 被加宽成 16×256×i1）。

---

## 3. 环境与复现

```bash
OPT=<你的 build>/bin/bishengir-opt
$OPT -hivm-enable-stride-align repro.mlir
```

本文附带三个自包含用例（都只依赖 `bishengir-opt`，不需要跑 NPU、不需要 triton）：

| 文件 | 形态 |
|---|---|
| `repro.mlir` | 写走 `arith.select`、读走 `scf.if`，**两个 use 都失败**（= 客户用例形状） |
| `repro2.mlir` | 写走 `arith.select`（失败），读**直接传播到了 subview** |
| `repro3.mlir` | **完全不含 `arith.select`**：写走 `scf.if` 结果，读直接传播到 subview |
| `ctlA.mlir` | 对照实验：`scf.if` 两个分支都 yield 同一个 buffer |

抓中间状态用 pass 自己的 debug 通道（构建需带 assertion）：

```bash
# 注入前的 IR（marks 已传播完，EnableAlignAllocation 即将动手）
$OPT -hivm-enable-stride-align -debug-only=hivm-enable-stride-align repro.mlir 2>&1 \
  | sed -n '/IR after propagating align marks/,/EnableAlignAllocation begin/p'

# 传播失败的判定过程
$OPT -hivm-enable-stride-align -debug-only=hivm-align-buffer-util repro.mlir 2>&1 \
  | grep "propagate unrealized conversion cast down"
```

一键重跑全部材料：

```bash
./run.sh <path-to-bishengir-opt>
```

### 附件清单

| 文件 | 内容 |
|---|---|
| `repro.mlir` / `repro2.mlir` / `repro3.mlir` / `ctlA.mlir` | 四个自包含用例 |
| `ir-before-inject.txt` | §5.1 的**逐字** dump（pass debug 输出原文） |
| `ir-after-inject.mlir` | §5.3 的**逐字** pass 输出 |
| `run.sh` | 一键重跑 |

> 正文 §5 的 IR 片段为便于阅读做了手工折行、并补了注释，**逐字原文以上面两个附件为准**。

---

## 4. 最小用例（`repro.mlir`）

```mlir
module attributes {
  hacc.target = #hacc.target<"Ascend950PR_9579">,
  hivm.module_core_type = #hivm.module_core_type<AIV>
} {
  func.func @sel_if_shared_buffer(%x: i1,
      %a: memref<16x128xi1, #hivm.address_space<ub>>,
      %c: memref<16x128xi1, #hivm.address_space<ub>>)
      attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %b = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>
    annotation.mark %b {
      hivm.stride_align_dims = array<i32: 1>,
      hivm.stride_align_value_in_byte = array<i32: 32>
    } : memref<16x128xi1, #hivm.address_space<ub>>
    %other = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>

    // 写侧：目的地在 %b 和 %other 之间二选一
    %sel = arith.select %x, %b, %other : memref<16x128xi1, #hivm.address_space<ub>>
    hivm.hir.copy ins(%a : memref<16x128xi1, #hivm.address_space<ub>>)
                  outs(%sel : memref<16x128xi1, #hivm.address_space<ub>>)

    // 读侧：%b 从 if 里流出来，再流进 %c
    %r = scf.if %x -> (memref<16x128xi1, #hivm.address_space<ub>>) {
      scf.yield %b : memref<16x128xi1, #hivm.address_space<ub>>
    } else {
      scf.yield %sel : memref<16x128xi1, #hivm.address_space<ub>>
    }
    hivm.hir.copy ins(%r : memref<16x128xi1, #hivm.address_space<ub>>)
                  outs(%c : memref<16x128xi1, #hivm.address_space<ub>>)
    return
  }
}
```

源程序语义（`x` 为真时）：`a ──copy──> %b ──if──> %r ──copy──> c`，即 `c == a`。

---

## 5. Inject 前后的 IR

### 5.1 Inject 前（pass 自己 dump 的 `IR after propagating align marks`）

marks 已经从 `annotation.mark` 传播到 alloc 上，`EnableAlignAllocation` 即将动手：

```mlir
func.func @sel_if_shared_buffer(%arg0: i1,
    %arg1: memref<16x128xi1, #hivm.address_space<ub>>,
    %arg2: memref<16x128xi1, #hivm.address_space<ub>>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %alloc = memref.alloc() {hivm.stride_align_dims = array<i32: 1>,
                           hivm.stride_align_value_in_byte = array<i32: 32>}
         : memref<16x128xi1, #hivm.address_space<ub>>
  %alloc_0 = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>
  %0 = arith.select %arg0, %alloc, %alloc_0 : memref<16x128xi1, #hivm.address_space<ub>>
  hivm.hir.copy ins(%arg1 : memref<16x128xi1, #hivm.address_space<ub>>)
                outs(%0 : memref<16x128xi1, #hivm.address_space<ub>>)
  %1 = scf.if %arg0 -> (memref<16x128xi1, #hivm.address_space<ub>>) {
    scf.yield %alloc : memref<16x128xi1, #hivm.address_space<ub>>
  } else {
    scf.yield %0 : memref<16x128xi1, #hivm.address_space<ub>>
  }
  hivm.hir.copy ins(%1 : memref<16x128xi1, #hivm.address_space<ub>>)
                outs(%arg2 : memref<16x128xi1, #hivm.address_space<ub>>)
  return
}
```

关键点：**`%alloc` 只有一块**，`arith.select` 和 `scf.yield` 共享它。

同一次运行的 debug 日志给出对齐计算：

```
alignUnits(3 entries)   = [1, 256, 1]
alignedShape(3 entries) = [16 : index, 256 : index, 1 : index]
subShape(3 entries)     = [16 : index, 128 : index, 1 : index]
```

即 16×128×i1 → 物理 16×256×1×i1，再 subview 回 16×128。

### 5.2 Inject 的中间一步（传播失败的判定）

`EnableAlignAllocation`（`EnableStrideAlign.cpp:355`）建加宽 alloc（`:406`）+ subview（`:420`），
然后调 `replaceAndPropagateMemRefType`（`:422`）。后者先插一个
`unrealized_conversion_cast`（`PropagateAlignUtil.cpp:1905-1908`）把 `%alloc` 的所有 use
顶掉，再按 user 类型逐个下推（`:1922-1970` 的 `TypeSwitch`）。两个 user 都被拒：

* **`arith.select`** → 落到 `propagateDefaultOp`（`:1323`）。该函数对**任何产出 memref 结果的 op
  一律拒绝**（`:1332` 的 `Cannot replace uses of memref for memref-producing operation`）。
  debug 日志实测只有这一条：

  ```
  [hivm-align-buffer-util] propagate unrealized conversion cast down default op :
    %1 = arith.select %arg0, %0, %alloc_1 : memref<16x128xi1, #hivm.address_space<ub>>
  ```

* **`scf.yield`（then 分支）** → `propagateYieldOp`（`:1251`）→ `propagateScfIfOp`（`:1208`）。
  该函数要求**两个分支 yield 的都是 conversion cast、且 cast 源类型相同**
  （`:1218-1220` 与 `:1222-1224` 两处 `return failure()`）。这里 else 分支 yield 的是
  `arith.select` 的结果，不是 cast → `getConversionSrc` 返回 `nullopt` → 失败。

被拒的 cast 和 user 都被打上 `PropagateFailure` 属性（`:1973-1977`；属性名字面量见
`include/.../AlignBuffer/Util.h:34`），留给 `handlePropagateFailure`（`EnableStrideAlign.cpp:791`）
收尾。

### 5.3 Inject 后（pass 最终输出，逐字）

```mlir
func.func @sel_if_shared_buffer(%arg0: i1,
    %arg1: memref<16x128xi1, #hivm.address_space<ub>>,
    %arg2: memref<16x128xi1, #hivm.address_space<ub>>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %alloc = memref.alloc() : memref<16x256x1xi1, #hivm.address_space<ub>>
  %subview = memref.subview %alloc[0, 0, 0] [16, 128, 1] [1, 1, 1]
           : memref<16x256x1xi1, #hivm.address_space<ub>>
          to memref<16x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
  %alloc_0 = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>   // 原来的 %other
  %alloc_1 = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>   // mirror #1
  hivm.hir.copy ins(%subview : memref<16x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>)
                outs(%alloc_1 : memref<16x128xi1, #hivm.address_space<ub>>)
  %0 = arith.select %arg0, %alloc_1, %alloc_0 : memref<16x128xi1, #hivm.address_space<ub>>
  hivm.hir.copy ins(%arg1 : memref<16x128xi1, #hivm.address_space<ub>>)
                outs(%0 : memref<16x128xi1, #hivm.address_space<ub>>)
  %1 = scf.if %arg0 -> (memref<16x128xi1, #hivm.address_space<ub>>) {
    %alloc_2 = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>> // mirror #2
    hivm.hir.copy ins(%subview : memref<16x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>)
                  outs(%alloc_2 : memref<16x128xi1, #hivm.address_space<ub>>)
    scf.yield %alloc_2 : memref<16x128xi1, #hivm.address_space<ub>>
  } else {
    scf.yield %0 : memref<16x128xi1, #hivm.address_space<ub>>
  }
  hivm.hir.copy ins(%1 : memref<16x128xi1, #hivm.address_space<ub>>)
                outs(%arg2 : memref<16x128xi1, #hivm.address_space<ub>>)
  return
}
```

**一块 `%alloc` 变成了三块内存**：加宽的 `%alloc`（经 `%subview` 访问）、mirror #1 `%alloc_1`、
mirror #2 `%alloc_2`。而且**没有任何一条 copy 把 mirror 写回 `%subview`**。

---

## 6. 为什么有问题

### 6.1 大白话

源程序说的是「这一块 buffer，有时候往里写，之后再从里面读出来」。对齐改写把这块 buffer 换了个
带 padding 的新家，但凡遇到一个它看不懂的 use（比如"目的地是二选一的"、"从 if 里流出来的"），
它就**另外复印一份**给那个 use 单独用。两个 use 各拿到一份复印件之后，**往复印件 A 上写的字，
复印件 B 上当然看不到**。原文（`%subview`）谁也没往上写，所以最后读出来的是一张白纸。

### 6.2 逐分支走查

`x` 为真（源程序期望 `c == a`）：

| 步骤 | inject 前 | inject 后 |
|---|---|---|
| `%sel` / `%0` | `= %b` | `= %alloc_1`（mirror #1） |
| `copy a → %sel` | `a` 落进 `%b` | `a` 落进 **mirror #1** |
| `%r` / `%1` | `= %b` | `= %alloc_2`（mirror #2） |
| `%1` 的内容 | 就是刚写的 `a` | `%subview` 的拷贝，而 `%subview` **从没被写过** |
| `copy %r → c` | `c = a` ✓ | `c = ` 未初始化数据 ✗ |

`x` 为假：`%0 = %alloc_0`，`a` 落进 `%alloc_0`；`%1 = %0 = %alloc_0`；`c = a` ✓。
**所以是条件性错误：只有 `x` 为真的那一半是错的**，这也是它容易被「有些 case 过了」掩盖的原因。

### 6.3 机械核对（不需要信上面的推理，自己 grep 就能查）

在 §5.3 的输出上：

```bash
# 1) 加宽 buffer 和它的 subview 从头到尾没有被写过 -> 结果是 0
grep -c 'outs(%subview\|outs(%alloc :' out.mlir
# 0

# 2) mirror #1 最后一次出现是作为 select 的操作数（第 8 行）；
#    第 9 行的 copy 可能写它，此后再无人读 -> 死写
grep -n '%alloc_1' out.mlir
# 6:  %alloc_1 = memref.alloc() ...
# 7:  hivm.hir.copy ins(%subview ...) outs(%alloc_1 ...)
# 8:  %0 = arith.select %arg0, %alloc_1, %alloc_0 ...

# 3) mirror #2 的内容只来自 %subview（即 §1 的"未初始化"），然后被 yield 出去喂给 c
grep -n '%alloc_2' out.mlir
# 11:  %alloc_2 = memref.alloc() ...
# 12:  hivm.hir.copy ins(%subview ...) outs(%alloc_2 ...)
# 13:  scf.yield %alloc_2 ...
```

即：**`a` 的数据写进了一个之后再没人读的 buffer；`c` 的数据来自一个从没被写过的 buffer。**

### 6.4 为什么兜底里的一致性回写没有救场

`handlePropagateFailure`（`:1678`）本来设计了一致性机制：建 mirror 时 `copy src→mirror`
（`:1696`），之后扫 mirror 上的写、补 `copy mirror→src` 回写（`:1702-1709`），再扫 src 上的写、
补 `copy src→mirror` 刷新（`:1710-1715`）。本例一条都没发出来，有两个原因：

1. **`findWriteOp`（`:1600`）跟不动"值转发"的 op。** 它只跟
   `ViewLikeOpInterface`（subview / cast / collapse / reinterpret_cast 等）、`func.call`、
   以及自身带内存效应的 user。`arith.select` 是 `Pure`，`getEffectsOnValue` 返回空；
   `scf.yield` 既不是 view-like 也没有内存效应。所以「经 select / 经 if 结果写 mirror」这件事
   它看不见，`writeNewDst` 是空的 → 不发回写。
   （对比：`memref.reinterpret_cast` 是 view-like，能跟进去，所以现有用例
   `propagate_failure_write_after_copy` 的回写是正常发出来的。）
2. **mirror 的创建点在 use 处（`:1693` 的 `setInsertionPoint(user)`），不在支配所有 use 的位置。**
   mirror #2 被建在 `scf.if` 的 then-region 里，region 外的写**不被它支配**，
   即使第 1 点修好了，`:1705` 的 `domInfo.dominates(newCopy, writeOp)` 也过不了，回写仍然发不出。

---

## 7. 为什么编译能过（为什么是静默的）

* 每块 mirror 都是 `memref.alloc()` 出来的**原始非 strided 类型**
  （`memref<16x128xi1, ub>`），所以 `arith.select` 两个操作数同型、`scf.if` 两个分支同型、
  `hivm.hir.copy` 的 ins/outs 同型 —— **类型层面完全自洽**。
* 实测 `bishengir-opt -hivm-enable-stride-align` 返回 **rc=0**，无任何 diagnostic；
  把输出再喂回 `bishengir-opt` 过一遍 verifier 也是 **rc=0**。
* 所以这个缺陷**不会在任何编译期检查上暴露**，只能表现为运行期数值错误。
  现网表现就是精度不过。

---

## 8. 范围：不限 `arith.select`

两个对照实验把两个失败原因分别证实：

**对照 A（`ctlA.mlir`）：把 else 分支也改成 `yield %b`。**
此时两个 yield 都是同类型 cast，`propagateScfIfOp` **成功**，`scf.if` 的结果直接变成对齐的
strided 类型、直接 yield `%subview`，**yield 处不再产生 mirror**：

```mlir
%1 = scf.if %arg0 -> (memref<16x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>) {
  scf.yield %subview : memref<16x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
} else {
  scf.yield %subview : memref<16x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
}
```

→ 证实 `scf.yield` 那条失败的原因确实是 `:1218-1224` 的「两分支必须都是同类型 cast」。
（注意对照 A **仍然是错的**，因为 select 侧的 mirror 还在，形态同 `repro2`。）

**对照 B（`repro3.mlir`）：把 `arith.select` 整个删掉**，只留单边 `scf.if` + 写 if 结果 +
直接读 `%b`。同样产出 mirror、同样没有回写、`c` 同样读到未初始化数据。

三个形态汇总：

| 用例 | 写侧 | 读侧 | 失败 use 数 | 结果 |
|---|---|---|---|---|
| `repro.mlir` | 经 `arith.select`（失败） | 经 `scf.if`（失败） | 2 | 错：写进 mirror#1，读自 mirror#2 |
| `repro2.mlir` | 经 `arith.select`（失败） | 直接传播到 `%subview`（成功） | 1 | 错：写进 mirror，读自未写过的 `%subview` |
| `repro3.mlir` | 经 `scf.if` 结果（失败） | 直接传播到 `%subview`（成功） | 1 | 错：同上，**完全不含 `arith.select`** |

**结论：判据不是"出现了 `arith.select`"，而是"被对齐的 buffer 有对齐类型传不下去的 use，
且这些 use 之间（或与传播成功的 use 之间）存在经该 buffer 的数据流"。**

---

## 9. 附带发现：现有用例把缺陷形状写成了期望值

`bishengir/test/Dialect/HIVM/hivm-enable-storage-align.mlir` 的
`copy_before_multiple_collapse`：同一个被对齐的 buffer 有 3 个 `memref.collapse_shape` user，
用例**明确断言**会产出 3 块 mirror（`CONTIGUOUS_0/1/2`）+ 3 次 `copy src→mirror`。

这 3 个 user 都只被读，所以不构成数值错误，但它是 §1 那个「每 use 一块」行为的直接固化：
**3 倍 UB 占用 + 2 次纯多余的拷贝**。排查时建议把这条用例一并看，它说明「每 use 一块 mirror」
当初是被当成预期行为写进回归的，而不是偶然。

另外 `hivm-enable-storage-align-propagate-failure-copy.mlir` 的
`scf_if_one_sided_stride_align` 里那条 `CHECK-NOT: hivm.hir.copy ins(%[[ALIGNED]]`
（断言 if 之前没有前向 copy）并不是刻意设计的惰性放置 —— 引入它的提交 `e60dafe55`
（`[HIVM] Fix one-sided scf.if align propagation`）只改了 `propagateScfIfOp` 的两个
`return UnrealizedCastOpVec{}` → `return failure()`，mirror 落在 then-region 内纯粹是
`:1693` 的 `setInsertionPoint(user)` 的副产物。

---

## 10. 代码定位索引

| 位置 | 作用 |
|---|---|
| `EnableStrideAlign.cpp:355` `EnableAlignAllocation` | 换 alloc 的 pattern |
| `EnableStrideAlign.cpp:406` / `:420` | 建加宽 alloc / 建 subview |
| `EnableStrideAlign.cpp:422` | 调 `replaceAndPropagateMemRefType` |
| `EnableStrideAlign.cpp:791` | 调 `handlePropagateFailure` |
| `PropagateAlignUtil.cpp:1896` `replaceAndPropagateMemRefType` | 插 cast 并逐 user 下推 |
| `PropagateAlignUtil.cpp:1922-1970` | user 类型分派的 `TypeSwitch` |
| `PropagateAlignUtil.cpp:1973-1977` | 打 `PropagateFailure` 标记 |
| `PropagateAlignUtil.cpp:1323` `propagateDefaultOp` | 拒绝一切产出 memref 结果的 op（`:1332` 日志） |
| `PropagateAlignUtil.cpp:1208` `propagateScfIfOp` | 要求两分支 yield 同类型 cast（`:1218-1224` 拒绝点） |
| `PropagateAlignUtil.cpp:1251` `propagateYieldOp` | yield 按父 op 分派 |
| `PropagateAlignUtil.cpp:1678` `handlePropagateFailure` | **缺陷所在**：`:1687` 的 use 循环内 `:1694` 建 mirror |
| `PropagateAlignUtil.cpp:1600` `findWriteOp` | **缺陷所在**：跟不动值转发 op，导致 `:1702-1715` 的回写不触发 |
| `include/bishengir/Dialect/HIVM/Transforms/AlignBuffer/Util.h:34` | `PropagateFailure` 属性名 |

补充事实：`AlignBuffer/` 整个目录对 `arith.select` **零引用**
（`grep -rn "SelectOp\|arith::Select" bishengir/{include,lib}/.../AlignBuffer/` 无输出），
所以 align info 也不会从 select 结果向上 union 到它的两个分支 buffer。

---

修法方案另议，本文只给现象、复现与定位。
