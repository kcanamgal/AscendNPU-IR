// RUN: bishengir-opt %s --hivm-bubble-up-extract-slice | FileCheck %s

// CHECK-LABEL: func.func @nz_softmax_m64_static(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x2x16x16xf32>, tensor<32xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: return %[[CALL]]#0, %[[CALL]]#1, %[[CALL]]#2
func.func @nz_softmax_m64_static(%score: tensor<16x4x16x16xf32>, %m: tensor<64xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>) {
  %p = tensor.empty() : tensor<8x4x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<64xf32>
  %bo = tensor.empty() : tensor<64xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  %ps = tensor.extract_slice %r#0[0, 2, 0, 0] [8, 2, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x4x16x32xf8E4M3FN> to tensor<8x2x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[32] [32] [1] {to_be_bubbled_slice} : tensor<64xf32> to tensor<32xf32>
  %ss = tensor.extract_slice %r#2[32] [32] [1] {to_be_bubbled_slice} : tensor<64xf32> to tensor<32xf32>
  return %ps, %ms, %ss : tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>
}

// CHECK-LABEL: func.func @nz_softmax_m64_dynamic(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x2x16x16xf32>, tensor<32xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: return %[[CALL]]#0, %[[CALL]]#1, %[[CALL]]#2
func.func @nz_softmax_m64_dynamic(%score: tensor<16x4x16x16xf32>, %m: tensor<64xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>) {
  %po = affine.apply affine_map<(d0)->(d0*2)>(%id)
  %so = affine.apply affine_map<(d0)->(d0*32)>(%id)
  %p = tensor.empty() : tensor<8x4x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<64xf32>
  %bo = tensor.empty() : tensor<64xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  %ps = tensor.extract_slice %r#0[0, %po, 0, 0] [8, 2, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x4x16x32xf8E4M3FN> to tensor<8x2x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[%so] [32] [1] {to_be_bubbled_slice} : tensor<64xf32> to tensor<32xf32>
  %ss = tensor.extract_slice %r#2[%so] [32] [1] {to_be_bubbled_slice} : tensor<64xf32> to tensor<32xf32>
  return %ps, %ms, %ss : tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>
}

// CHECK-LABEL: func.func @nz_softmax_m64_unmarked(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: tensor.extract_slice %[[CALL]]#0
// CHECK: return
func.func @nz_softmax_m64_unmarked(%score: tensor<16x4x16x16xf32>, %m: tensor<64xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>) {
  %p = tensor.empty() : tensor<8x4x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<64xf32>
  %bo = tensor.empty() : tensor<64xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "test_softmax"} "test_softmax" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  %ps = tensor.extract_slice %r#0[0, 2, 0, 0] [8, 2, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x4x16x32xf8E4M3FN> to tensor<8x2x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[32] [32] [1] {to_be_bubbled_slice} : tensor<64xf32> to tensor<32xf32>
  %ss = tensor.extract_slice %r#2[32] [32] [1] {to_be_bubbled_slice} : tensor<64xf32> to tensor<32xf32>
  return %ps, %ms, %ss : tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>
}

// CHECK-LABEL: func.func @nz_softmax_m64_mismatched_rows(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: tensor.extract_slice %[[CALL]]#0
// CHECK: return
func.func @nz_softmax_m64_mismatched_rows(%score: tensor<16x4x16x16xf32>, %m: tensor<64xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>) {
  %p = tensor.empty() : tensor<8x4x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<64xf32>
  %bo = tensor.empty() : tensor<64xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  %ps = tensor.extract_slice %r#0[0, 2, 0, 0] [8, 2, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x4x16x32xf8E4M3FN> to tensor<8x2x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[0] [32] [1] {to_be_bubbled_slice} : tensor<64xf32> to tensor<32xf32>
  %ss = tensor.extract_slice %r#2[0] [32] [1] {to_be_bubbled_slice} : tensor<64xf32> to tensor<32xf32>
  return %ps, %ms, %ss : tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>
}

// CHECK-LABEL: func.func @nz_softmax_m64_unaligned(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: tensor.extract_slice %[[CALL]]#0
// CHECK: return
func.func @nz_softmax_m64_unaligned(%score: tensor<16x4x16x16xf32>, %m: tensor<64xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>) {
  %p = tensor.empty() : tensor<8x4x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<64xf32>
  %bo = tensor.empty() : tensor<64xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  %ps = tensor.extract_slice %r#0[0, 2, 0, 0] [8, 2, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x4x16x32xf8E4M3FN> to tensor<8x2x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[1] [32] [1] {to_be_bubbled_slice} : tensor<64xf32> to tensor<32xf32>
  %ss = tensor.extract_slice %r#2[1] [32] [1] {to_be_bubbled_slice} : tensor<64xf32> to tensor<32xf32>
  return %ps, %ms, %ss : tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>
}

// CHECK-LABEL: func.func @nz_softmax_m64_columns(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: tensor.extract_slice %[[CALL]]#0
// CHECK: return
func.func @nz_softmax_m64_columns(%score: tensor<16x4x16x16xf32>, %m: tensor<64xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<4x4x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>) {
  %p = tensor.empty() : tensor<8x4x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<64xf32>
  %bo = tensor.empty() : tensor<64xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  %ps = tensor.extract_slice %r#0[0, 0, 0, 0] [4, 4, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x4x16x32xf8E4M3FN> to tensor<4x4x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[32] [32] [1] {to_be_bubbled_slice} : tensor<64xf32> to tensor<32xf32>
  %ss = tensor.extract_slice %r#2[32] [32] [1] {to_be_bubbled_slice} : tensor<64xf32> to tensor<32xf32>
  return %ps, %ms, %ss : tensor<4x4x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>
}

// CHECK-LABEL: func.func @nz_softmax_m128_static(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: return %[[CALL]]#0, %[[CALL]]#1, %[[CALL]]#2
func.func @nz_softmax_m128_static(%score: tensor<16x8x16x16xf32>, %m: tensor<128xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) {
  %p = tensor.empty() : tensor<8x8x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<128xf32>
  %bo = tensor.empty() : tensor<128xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x8x16x16xf32>, tensor<128xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>) -> (tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>)
  %ps = tensor.extract_slice %r#0[0, 4, 0, 0] [8, 4, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x8x16x32xf8E4M3FN> to tensor<8x4x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[64] [64] [1] {to_be_bubbled_slice} : tensor<128xf32> to tensor<64xf32>
  %ss = tensor.extract_slice %r#2[64] [64] [1] {to_be_bubbled_slice} : tensor<128xf32> to tensor<64xf32>
  return %ps, %ms, %ss : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>
}

// CHECK-LABEL: func.func @nz_softmax_m128_dynamic(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: return %[[CALL]]#0, %[[CALL]]#1, %[[CALL]]#2
func.func @nz_softmax_m128_dynamic(%score: tensor<16x8x16x16xf32>, %m: tensor<128xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) {
  %po = affine.apply affine_map<(d0)->(d0*4)>(%id)
  %so = affine.apply affine_map<(d0)->(d0*64)>(%id)
  %p = tensor.empty() : tensor<8x8x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<128xf32>
  %bo = tensor.empty() : tensor<128xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x8x16x16xf32>, tensor<128xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>) -> (tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>)
  %ps = tensor.extract_slice %r#0[0, %po, 0, 0] [8, 4, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x8x16x32xf8E4M3FN> to tensor<8x4x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[%so] [64] [1] {to_be_bubbled_slice} : tensor<128xf32> to tensor<64xf32>
  %ss = tensor.extract_slice %r#2[%so] [64] [1] {to_be_bubbled_slice} : tensor<128xf32> to tensor<64xf32>
  return %ps, %ms, %ss : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>
}

// CHECK-LABEL: func.func @nz_softmax_m128_unmarked(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x8x16x16xf32>, tensor<128xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: tensor.extract_slice %[[CALL]]#0
// CHECK: return
func.func @nz_softmax_m128_unmarked(%score: tensor<16x8x16x16xf32>, %m: tensor<128xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) {
  %p = tensor.empty() : tensor<8x8x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<128xf32>
  %bo = tensor.empty() : tensor<128xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "test_softmax"} "test_softmax" ins(%score, %m, %lut : tensor<16x8x16x16xf32>, tensor<128xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>) -> (tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>)
  %ps = tensor.extract_slice %r#0[0, 4, 0, 0] [8, 4, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x8x16x32xf8E4M3FN> to tensor<8x4x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[64] [64] [1] {to_be_bubbled_slice} : tensor<128xf32> to tensor<64xf32>
  %ss = tensor.extract_slice %r#2[64] [64] [1] {to_be_bubbled_slice} : tensor<128xf32> to tensor<64xf32>
  return %ps, %ms, %ss : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>
}

// CHECK-LABEL: func.func @nz_softmax_m128_mismatched_rows(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x8x16x16xf32>, tensor<128xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: tensor.extract_slice %[[CALL]]#0
// CHECK: return
func.func @nz_softmax_m128_mismatched_rows(%score: tensor<16x8x16x16xf32>, %m: tensor<128xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) {
  %p = tensor.empty() : tensor<8x8x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<128xf32>
  %bo = tensor.empty() : tensor<128xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x8x16x16xf32>, tensor<128xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>) -> (tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>)
  %ps = tensor.extract_slice %r#0[0, 4, 0, 0] [8, 4, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x8x16x32xf8E4M3FN> to tensor<8x4x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[0] [64] [1] {to_be_bubbled_slice} : tensor<128xf32> to tensor<64xf32>
  %ss = tensor.extract_slice %r#2[0] [64] [1] {to_be_bubbled_slice} : tensor<128xf32> to tensor<64xf32>
  return %ps, %ms, %ss : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>
}

// CHECK-LABEL: func.func @nz_softmax_m128_unaligned(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x8x16x16xf32>, tensor<128xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: tensor.extract_slice %[[CALL]]#0
// CHECK: return
func.func @nz_softmax_m128_unaligned(%score: tensor<16x8x16x16xf32>, %m: tensor<128xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) {
  %p = tensor.empty() : tensor<8x8x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<128xf32>
  %bo = tensor.empty() : tensor<128xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x8x16x16xf32>, tensor<128xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>) -> (tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>)
  %ps = tensor.extract_slice %r#0[0, 4, 0, 0] [8, 4, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x8x16x32xf8E4M3FN> to tensor<8x4x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[1] [64] [1] {to_be_bubbled_slice} : tensor<128xf32> to tensor<64xf32>
  %ss = tensor.extract_slice %r#2[1] [64] [1] {to_be_bubbled_slice} : tensor<128xf32> to tensor<64xf32>
  return %ps, %ms, %ss : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>
}

// CHECK-LABEL: func.func @nz_softmax_m128_columns(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x8x16x16xf32>, tensor<128xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: tensor.extract_slice %[[CALL]]#0
// CHECK: return
func.func @nz_softmax_m128_columns(%score: tensor<16x8x16x16xf32>, %m: tensor<128xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<4x8x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) {
  %p = tensor.empty() : tensor<8x8x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<128xf32>
  %bo = tensor.empty() : tensor<128xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x8x16x16xf32>, tensor<128xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>) -> (tensor<8x8x16x32xf8E4M3FN>, tensor<128xf32>, tensor<128xf32>)
  %ps = tensor.extract_slice %r#0[0, 0, 0, 0] [4, 8, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x8x16x32xf8E4M3FN> to tensor<4x8x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[64] [64] [1] {to_be_bubbled_slice} : tensor<128xf32> to tensor<64xf32>
  %ss = tensor.extract_slice %r#2[64] [64] [1] {to_be_bubbled_slice} : tensor<128xf32> to tensor<64xf32>
  return %ps, %ms, %ss : tensor<4x8x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>
}

// CHECK-LABEL: func.func @nz_softmax_m32_unsupported_m(
// CHECK: %[[CALL:.*]]:3 = hivm.hir.custom
// CHECK-SAME: ins({{.*}} : tensor<16x2x16x16xf32>, tensor<32xf32>, tensor<256xi8>)
// CHECK-SAME: outs({{.*}} : tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>)
// CHECK-NOT: hivm.hir.custom
// CHECK: tensor.extract_slice %[[CALL]]#0
// CHECK: return
func.func @nz_softmax_m32_unsupported_m(%score: tensor<16x2x16x16xf32>, %m: tensor<32xf32>, %lut: tensor<256xi8>, %id: index) -> (tensor<8x1x16x32xf8E4M3FN>, tensor<16xf32>, tensor<16xf32>) {
  %p = tensor.empty() : tensor<8x2x16x32xf8E4M3FN>
  %mo = tensor.empty() : tensor<32xf32>
  %bo = tensor.empty() : tensor<32xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x2x16x16xf32>, tensor<32xf32>, tensor<256xi8>) outs(%p, %mo, %bo : tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>) -> (tensor<8x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>)
  %ps = tensor.extract_slice %r#0[0, 1, 0, 0] [8, 1, 16, 32] [1, 1, 1, 1] {to_be_bubbled_slice} : tensor<8x2x16x32xf8E4M3FN> to tensor<8x1x16x32xf8E4M3FN>
  %ms = tensor.extract_slice %r#1[16] [16] [1] {to_be_bubbled_slice} : tensor<32xf32> to tensor<16xf32>
  %ss = tensor.extract_slice %r#2[16] [16] [1] {to_be_bubbled_slice} : tensor<32xf32> to tensor<16xf32>
  return %ps, %ms, %ss : tensor<8x1x16x32xf8E4M3FN>, tensor<16xf32>, tensor<16xf32>
}
