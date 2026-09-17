// RUN: bishengir-opt %s -canonicalize --hivm-bind-sub-block='enable-tile=false' | FileCheck %s
// CHECK-LABEL: func.func @memref_writes
// CHECK-NOT: scf.if
// CHECK: hivm.hir.custom
// CHECK-SAME: "__builtin_online_softmax_nz"
// CHECK-NOT: scf.if
// CHECK: return
func.func @memref_writes(%score: memref<16x4x16x16xf32>, %m: memref<64xf32>, %lut: memref<256xi8>, %p: memref<8x4x16x32xf8E4M3FN>, %mn: memref<64xf32>, %sum: memref<64xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
  hivm.hir.custom {gm_addr_args_indices = array<i32>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : memref<16x4x16x16xf32>, memref<64xf32>, memref<256xi8>) outs(%p, %mn, %sum : memref<8x4x16x32xf8E4M3FN>, memref<64xf32>, memref<64xf32>)
  return
}
