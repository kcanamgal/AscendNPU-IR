// RUN: split-file %s %t
// RUN: bishengir-opt %t/paired.mlir --hivm-bind-sub-block | FileCheck %s --check-prefix=ROW
// RUN: bishengir-opt %t/extra-root-user.mlir --hivm-bind-sub-block | FileCheck %s --check-prefix=ROLLBACK
// RUN: bishengir-opt %t/mismatched-selectors.mlir --hivm-bind-sub-block | FileCheck %s --check-prefix=ROLLBACK
// RUN: bishengir-opt %t/overlap.mlir --hivm-bind-sub-block | FileCheck %s --check-prefix=ROLLBACK
// ROW-LABEL: func.func @cube
// ROW: %[[A:.*]] = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
// ROW: %[[B:.*]] = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
// ROW: %[[ROOT:.*]] = scf.if %arg0 -> (memref<32x4x16x16xf16, #hivm.address_space<ub>>) {
// ROW: scf.yield %[[A]]
// ROW: } else {
// ROW: scf.yield %[[B]]
// ROW: memref.subview %[[ROOT]][0, 0, 0, 0] [16, 4, 16, 16]
// ROW: hivm.hir.fixpipe
// ROW-SAME: dual_dst_mode = <ROW_SPLIT>
// ROW: memref.subview %[[ROOT]][16, 0, 0, 0] [16, 4, 16, 16]
// ROW-SAME: offset: 16384
// ROW: hivm.hir.fixpipe
// ROW-SAME: dual_dst_mode = <ROW_SPLIT>
// ROW-LABEL: func.func @vector
// ROW: memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
// ROW: memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
// ROW: hivm.hir.custom
// ROW-SAME: tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>
// ROW-NOT: limit_sub_block_id0
// ROLLBACK-LABEL: func.func @cube
// ROLLBACK: memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
// ROLLBACK-NOT: dual_dst_mode = <ROW_SPLIT>
// ROLLBACK-LABEL: func.func @vector
// ROLLBACK: hivm.hir.custom
// ROLLBACK-SAME: tensor<32x8x16x16xf16>, tensor<128xf16>, tensor<256xi8>
//--- paired.mlir
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @cube(%cond: i1, %other: i1, %scale: f32, %s0: tensor<128x256xf32>, %s1: tensor<128x256xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix} {
    %r0 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r0 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %r1 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r1 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %root = scf.if %cond -> memref<32x8x16x16xf16, #hivm.address_space<ub>> {
      scf.yield %r0 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    } else {
      scf.yield %r1 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    }
    %a = memref.subview %root[0, 0, 0, 0] [16, 8, 16, 16] [1, 1, 1, 1] : memref<32x8x16x16xf16, #hivm.address_space<ub>> to memref<16x8x16x16xf16, strided<[2048, 256, 16, 1]>, #hivm.address_space<ub>>
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%s0 : tensor<128x256xf32>) outs(%a : memref<16x8x16x16xf16, strided<[2048, 256, 16, 1]>, #hivm.address_space<ub>>) quant_scale = %scale : f32
    %b = memref.subview %root[16, 0, 0, 0] [16, 8, 16, 16] [1, 1, 1, 1] : memref<32x8x16x16xf16, #hivm.address_space<ub>> to memref<16x8x16x16xf16, strided<[2048, 256, 16, 1], offset: 32768>, #hivm.address_space<ub>>
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%s1 : tensor<128x256xf32>) outs(%b : memref<16x8x16x16xf16, strided<[2048, 256, 16, 1], offset: 32768>, #hivm.address_space<ub>>) quant_scale = %scale : f32
    return
  }
  func.func @vector(%cond: i1, %other: i1, %m: tensor<128xf16>, %lut: tensor<256xi8>, %dst: memref<16x8x16x32xf8E4M3FN>, %mdst: memref<128xf16>, %sdst: memref<128xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %r0 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r0 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %r1 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r1 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %root = scf.if %cond -> memref<32x8x16x16xf16, #hivm.address_space<ub>> {
      scf.yield %r0 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    } else {
      scf.yield %r1 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    }
    %s = bufferization.to_tensor %root restrict writable : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %p = tensor.empty() : tensor<16x8x16x32xf8E4M3FN>
    %mn = tensor.empty() : tensor<128xf16>
    %sum = tensor.empty() : tensor<128xf32>
    %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %m, %lut : tensor<32x8x16x16xf16>, tensor<128xf16>, tensor<256xi8>) outs(%p, %mn, %sum : tensor<16x8x16x32xf8E4M3FN>, tensor<128xf16>, tensor<128xf32>) -> (tensor<16x8x16x32xf8E4M3FN>, tensor<128xf16>, tensor<128xf32>)
    hivm.hir.copy ins(%r#0 : tensor<16x8x16x32xf8E4M3FN>) outs(%dst : memref<16x8x16x32xf8E4M3FN>)
    hivm.hir.copy ins(%r#1 : tensor<128xf16>) outs(%mdst : memref<128xf16>)
    hivm.hir.copy ins(%r#2 : tensor<128xf32>) outs(%sdst : memref<128xf32>)
    return
  }
}
//--- extra-root-user.mlir
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func private @capture(memref<32x8x16x16xf16, #hivm.address_space<ub>>)
  func.func @cube(%cond: i1, %other: i1, %scale: f32, %s0: tensor<128x256xf32>, %s1: tensor<128x256xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix} {
    %r0 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r0 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %r1 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r1 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %root = scf.if %cond -> memref<32x8x16x16xf16, #hivm.address_space<ub>> {
      scf.yield %r0 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    } else {
      scf.yield %r1 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    }
    %a = memref.subview %root[0, 0, 0, 0] [16, 8, 16, 16] [1, 1, 1, 1] : memref<32x8x16x16xf16, #hivm.address_space<ub>> to memref<16x8x16x16xf16, strided<[2048, 256, 16, 1]>, #hivm.address_space<ub>>
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%s0 : tensor<128x256xf32>) outs(%a : memref<16x8x16x16xf16, strided<[2048, 256, 16, 1]>, #hivm.address_space<ub>>) quant_scale = %scale : f32
    %b = memref.subview %root[16, 0, 0, 0] [16, 8, 16, 16] [1, 1, 1, 1] : memref<32x8x16x16xf16, #hivm.address_space<ub>> to memref<16x8x16x16xf16, strided<[2048, 256, 16, 1], offset: 32768>, #hivm.address_space<ub>>
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%s1 : tensor<128x256xf32>) outs(%b : memref<16x8x16x16xf16, strided<[2048, 256, 16, 1], offset: 32768>, #hivm.address_space<ub>>) quant_scale = %scale : f32
    func.call @capture(%r0) : (memref<32x8x16x16xf16, #hivm.address_space<ub>>) -> ()
    return
  }
  func.func @vector(%cond: i1, %other: i1, %m: tensor<128xf16>, %lut: tensor<256xi8>, %dst: memref<16x8x16x32xf8E4M3FN>, %mdst: memref<128xf16>, %sdst: memref<128xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %r0 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r0 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %r1 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r1 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %root = scf.if %cond -> memref<32x8x16x16xf16, #hivm.address_space<ub>> {
      scf.yield %r0 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    } else {
      scf.yield %r1 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    }
    %s = bufferization.to_tensor %root restrict writable : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %p = tensor.empty() : tensor<16x8x16x32xf8E4M3FN>
    %mn = tensor.empty() : tensor<128xf16>
    %sum = tensor.empty() : tensor<128xf32>
    %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %m, %lut : tensor<32x8x16x16xf16>, tensor<128xf16>, tensor<256xi8>) outs(%p, %mn, %sum : tensor<16x8x16x32xf8E4M3FN>, tensor<128xf16>, tensor<128xf32>) -> (tensor<16x8x16x32xf8E4M3FN>, tensor<128xf16>, tensor<128xf32>)
    hivm.hir.copy ins(%r#0 : tensor<16x8x16x32xf8E4M3FN>) outs(%dst : memref<16x8x16x32xf8E4M3FN>)
    hivm.hir.copy ins(%r#1 : tensor<128xf16>) outs(%mdst : memref<128xf16>)
    hivm.hir.copy ins(%r#2 : tensor<128xf32>) outs(%sdst : memref<128xf32>)
    return
  }
}
//--- mismatched-selectors.mlir
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @cube(%cond: i1, %other: i1, %scale: f32, %s0: tensor<128x256xf32>, %s1: tensor<128x256xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix} {
    %r0 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r0 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %r1 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r1 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %root = scf.if %cond -> memref<32x8x16x16xf16, #hivm.address_space<ub>> {
      scf.yield %r0 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    } else {
      scf.yield %r1 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    }
    %a = memref.subview %root[0, 0, 0, 0] [16, 8, 16, 16] [1, 1, 1, 1] : memref<32x8x16x16xf16, #hivm.address_space<ub>> to memref<16x8x16x16xf16, strided<[2048, 256, 16, 1]>, #hivm.address_space<ub>>
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%s0 : tensor<128x256xf32>) outs(%a : memref<16x8x16x16xf16, strided<[2048, 256, 16, 1]>, #hivm.address_space<ub>>) quant_scale = %scale : f32
    %otherroot = scf.if %other -> memref<32x8x16x16xf16, #hivm.address_space<ub>> {
      scf.yield %r0 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    } else {
      scf.yield %r1 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    }
    %b = memref.subview %otherroot[16, 0, 0, 0] [16, 8, 16, 16] [1, 1, 1, 1] : memref<32x8x16x16xf16, #hivm.address_space<ub>> to memref<16x8x16x16xf16, strided<[2048, 256, 16, 1], offset: 32768>, #hivm.address_space<ub>>
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%s1 : tensor<128x256xf32>) outs(%b : memref<16x8x16x16xf16, strided<[2048, 256, 16, 1], offset: 32768>, #hivm.address_space<ub>>) quant_scale = %scale : f32
    return
  }
  func.func @vector(%cond: i1, %other: i1, %m: tensor<128xf16>, %lut: tensor<256xi8>, %dst: memref<16x8x16x32xf8E4M3FN>, %mdst: memref<128xf16>, %sdst: memref<128xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %r0 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r0 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %r1 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r1 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %root = scf.if %cond -> memref<32x8x16x16xf16, #hivm.address_space<ub>> {
      scf.yield %r0 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    } else {
      scf.yield %r1 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    }
    %s = bufferization.to_tensor %root restrict writable : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %p = tensor.empty() : tensor<16x8x16x32xf8E4M3FN>
    %mn = tensor.empty() : tensor<128xf16>
    %sum = tensor.empty() : tensor<128xf32>
    %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %m, %lut : tensor<32x8x16x16xf16>, tensor<128xf16>, tensor<256xi8>) outs(%p, %mn, %sum : tensor<16x8x16x32xf8E4M3FN>, tensor<128xf16>, tensor<128xf32>) -> (tensor<16x8x16x32xf8E4M3FN>, tensor<128xf16>, tensor<128xf32>)
    hivm.hir.copy ins(%r#0 : tensor<16x8x16x32xf8E4M3FN>) outs(%dst : memref<16x8x16x32xf8E4M3FN>)
    hivm.hir.copy ins(%r#1 : tensor<128xf16>) outs(%mdst : memref<128xf16>)
    hivm.hir.copy ins(%r#2 : tensor<128xf32>) outs(%sdst : memref<128xf32>)
    return
  }
}
//--- overlap.mlir
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @cube(%cond: i1, %other: i1, %scale: f32, %s0: tensor<128x256xf32>, %s1: tensor<128x256xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix} {
    %r0 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r0 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %r1 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r1 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %root = scf.if %cond -> memref<32x8x16x16xf16, #hivm.address_space<ub>> {
      scf.yield %r0 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    } else {
      scf.yield %r1 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    }
    %a = memref.subview %root[0, 0, 0, 0] [16, 8, 16, 16] [1, 1, 1, 1] : memref<32x8x16x16xf16, #hivm.address_space<ub>> to memref<16x8x16x16xf16, strided<[2048, 256, 16, 1]>, #hivm.address_space<ub>>
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%s0 : tensor<128x256xf32>) outs(%a : memref<16x8x16x16xf16, strided<[2048, 256, 16, 1]>, #hivm.address_space<ub>>) quant_scale = %scale : f32
    %b = memref.subview %root[0, 0, 0, 0] [16, 8, 16, 16] [1, 1, 1, 1] : memref<32x8x16x16xf16, #hivm.address_space<ub>> to memref<16x8x16x16xf16, strided<[2048, 256, 16, 1]>, #hivm.address_space<ub>>
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%s1 : tensor<128x256xf32>) outs(%b : memref<16x8x16x16xf16, strided<[2048, 256, 16, 1]>, #hivm.address_space<ub>>) quant_scale = %scale : f32
    return
  }
  func.func @vector(%cond: i1, %other: i1, %m: tensor<128xf16>, %lut: tensor<256xi8>, %dst: memref<16x8x16x32xf8E4M3FN>, %mdst: memref<128xf16>, %sdst: memref<128xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %r0 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r0 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %r1 = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %r1 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %root = scf.if %cond -> memref<32x8x16x16xf16, #hivm.address_space<ub>> {
      scf.yield %r0 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    } else {
      scf.yield %r1 : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    }
    %s = bufferization.to_tensor %root restrict writable : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %p = tensor.empty() : tensor<16x8x16x32xf8E4M3FN>
    %mn = tensor.empty() : tensor<128xf16>
    %sum = tensor.empty() : tensor<128xf32>
    %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %m, %lut : tensor<32x8x16x16xf16>, tensor<128xf16>, tensor<256xi8>) outs(%p, %mn, %sum : tensor<16x8x16x32xf8E4M3FN>, tensor<128xf16>, tensor<128xf32>) -> (tensor<16x8x16x32xf8E4M3FN>, tensor<128xf16>, tensor<128xf32>)
    hivm.hir.copy ins(%r#0 : tensor<16x8x16x32xf8E4M3FN>) outs(%dst : memref<16x8x16x32xf8E4M3FN>)
    hivm.hir.copy ins(%r#1 : tensor<128xf16>) outs(%mdst : memref<128xf16>)
    hivm.hir.copy ins(%r#2 : tensor<128xf32>) outs(%sdst : memref<128xf32>)
    return
  }
}
