// RUN: bishengir-opt %s -verify-diagnostics
// Half scores must not accept arbitrary FP32 old maxima.
func.func @f16_n512_reject_f32_m(%score: memref<32x4x16x16xf16>, %m: memref<64xf32>, %lut: memref<256xi8>, %p: memref<16x4x16x32xf8E4M3FN, strided<[4096,512,32,1]>>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  // expected-error@+1 {{online_softmax_nz requires}}
  hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : memref<32x4x16x16xf16>, memref<64xf32>, memref<256xi8>) outs(%p, %mn, %sum : memref<16x4x16x32xf8E4M3FN, strided<[4096,512,32,1]>>, memref<64xf16>, memref<64xf32>)
  return
}
