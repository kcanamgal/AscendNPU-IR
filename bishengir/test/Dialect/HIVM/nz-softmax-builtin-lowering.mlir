// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9589 -canonicalize -convert-hivm-to-std="mark-libcall-noinline=true" | FileCheck %s
// CHECK: func.func private @online_softmax_nz_f32_f8e4m3fn
// CHECK-SAME: hacc.always_inline
// CHECK: call @online_softmax_nz_f32_f8e4m3fn
func.func @memref_writes(%score: memref<16x4x16x16xf32>, %m: memref<64xf32>, %lut: memref<256xi8>, %p: memref<8x4x16x32xf8E4M3FN>, %mn: memref<64xf32>, %sum: memref<64xf32>) {
  hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : memref<16x4x16x16xf32>, memref<64xf32>, memref<256xi8>) outs(%p, %mn, %sum : memref<8x4x16x32xf8E4M3FN>, memref<64xf32>, memref<64xf32>)
  return
}
