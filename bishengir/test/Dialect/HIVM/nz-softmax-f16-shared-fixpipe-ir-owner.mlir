// F322F16 tests conversion/binding only, NOT scalar PRE_QUANT mode 32.
// Quantization requires software row splitting (two SINGLE hardware drains).
// The 4D half dual template registration and scalar mode are separate blockers.
// RUN: bishengir-opt %s --hivm-bind-sub-block | FileCheck %s
// Both sibling FIXPIPE writers must survive AIC propagation, or the entire
// AIV row split silently rolls back. The second offset is in physical half units.
// CHECK-LABEL: func.func @cube
// CHECK: %[[ROOT:.*]] = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
// CHECK: memref.subview %[[ROOT]][0, 0, 0, 0] [16, 4, 16, 16]
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: dual_dst_mode = <ROW_SPLIT>
// CHECK: memref.subview %[[ROOT]][16, 0, 0, 0] [16, 4, 16, 16]
// CHECK-SAME: offset: 16384
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: dual_dst_mode = <ROW_SPLIT>
// CHECK-LABEL: func.func @vector
// CHECK: memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
// CHECK: hivm.hir.custom
// CHECK-SAME: tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>
// CHECK-NOT: limit_sub_block_id0
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @cube(%scale: f32, %s0: tensor<128x256xf32>, %s1: tensor<128x256xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix} {
    %root = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %root {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    %a = memref.subview %root[0, 0, 0, 0] [16, 8, 16, 16] [1, 1, 1, 1] : memref<32x8x16x16xf16, #hivm.address_space<ub>> to memref<16x8x16x16xf16, strided<[2048, 256, 16, 1]>, #hivm.address_space<ub>>
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%s0 : tensor<128x256xf32>) outs(%a : memref<16x8x16x16xf16, strided<[2048, 256, 16, 1]>, #hivm.address_space<ub>>) quant_scale = %scale : f32
    %b = memref.subview %root[16, 0, 0, 0] [16, 8, 16, 16] [1, 1, 1, 1] : memref<32x8x16x16xf16, #hivm.address_space<ub>> to memref<16x8x16x16xf16, strided<[2048, 256, 16, 1], offset: 32768>, #hivm.address_space<ub>>
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%s1 : tensor<128x256xf32>) outs(%b : memref<16x8x16x16xf16, strided<[2048, 256, 16, 1], offset: 32768>, #hivm.address_space<ub>>) quant_scale = %scale : f32
    return
  }
  func.func @vector(%m: tensor<128xf16>, %lut: tensor<256xi8>, %dst: memref<16x8x16x32xf8E4M3FN>, %mdst: memref<128xf16>, %sdst: memref<128xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %root = memref.alloc() : memref<32x8x16x16xf16, #hivm.address_space<ub>>
    annotation.mark %root {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x8x16x16xf16, #hivm.address_space<ub>>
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
