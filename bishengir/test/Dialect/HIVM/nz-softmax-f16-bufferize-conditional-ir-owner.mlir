// RUN: split-file %s %t
// RUN: bishengir-opt %t/memref.mlir --one-shot-bufferize | FileCheck %s --check-prefix=MEMREF --implicit-check-not=memref.copy
// RUN: bishengir-opt %t/receiver.mlir --one-shot-bufferize | FileCheck %s --check-prefix=RECEIVER --implicit-check-not=memref.copy
// RUN: not bishengir-opt %t/external.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not bishengir-opt %t/same-root.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not bishengir-opt %t/same-id.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not bishengir-opt %t/missing-mark.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not bishengir-opt %t/capture.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not bishengir-opt %t/post-root-alias.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not bishengir-opt %t/post-selected-alias.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not bishengir-opt %t/other-selector.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not bishengir-opt %t/branch-call.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not bishengir-opt %t/wrong-shape.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=REJECT
// REJECT: FP16 requires an exclusive two-root whole-slot selector
//--- memref.mlir
// MEMREF: %[[A:.*]] = memref.alloc() {{.*}} : memref<65536xi8, #hivm.address_space<ub>>
// MEMREF: %[[B:.*]] = memref.alloc() {{.*}} : memref<65536xi8, #hivm.address_space<ub>>
// MEMREF-NOT: memref.alloc
// MEMREF: %[[ROOT:.*]] = scf.if %arg0 -> (memref<65536xi8, #hivm.address_space<ub>>) {
// MEMREF: scf.yield %[[A]]
// MEMREF: } else {
// MEMREF: scf.yield %[[B]]
// MEMREF: }
// MEMREF-NOT: memref.alloc
// MEMREF: %[[SCORE:.*]] = memref.view %[[ROOT]]{{.*}} to memref<32x4x16x16xf16
// MEMREF: %[[FLAT:.*]] = memref.view %[[ROOT]]{{.*}} to memref<65536xf8E4M3FN
// MEMREF: %[[P:.*]] = memref.reinterpret_cast %[[FLAT]]
// MEMREF-SAME: strides: [4096, 512, 32, 1]
// MEMREF-NOT: memref.alloc
// MEMREF: hivm.hir.custom
// MEMREF-SAME: ins(%[[SCORE]],
// MEMREF-SAME: outs(%[[P]],
// MEMREF-SAME: memref<64xf16>, memref<64xf32>
// MEMREF-NOT: memref.alloc
// MEMREF: return
func.func @selected(%cond: i1, %other: i1, %external: memref<32x4x16x16xf16, #hivm.address_space<ub>>, %m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %b {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %slot = scf.if %cond -> memref<32x4x16x16xf16, #hivm.address_space<ub>> {
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  } else {
    scf.yield %b : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  }
  %s = bufferization.to_tensor %slot restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}
//--- receiver.mlir
// RECEIVER: %[[A:.*]] = memref.alloc() {{.*}} : memref<65536xi8, #hivm.address_space<ub>>
// RECEIVER: %[[B:.*]] = memref.alloc() {{.*}} : memref<65536xi8, #hivm.address_space<ub>>
// RECEIVER-NOT: memref.alloc
// RECEIVER: %[[ROOT:.*]] = scf.if %arg0 -> (memref<65536xi8, #hivm.address_space<ub>>) {
// RECEIVER: hivm.hir.sync_block_wait[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
// RECEIVER: scf.yield %[[A]]
// RECEIVER: } else {
// RECEIVER: hivm.hir.sync_block_wait[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 7
// RECEIVER: scf.yield %[[B]]
// RECEIVER: }
// RECEIVER-NOT: memref.alloc
// RECEIVER: %[[CAST:.*]] = memref.memory_space_cast %[[ROOT]]
// RECEIVER: %[[SCORE:.*]] = memref.view %[[CAST]]{{.*}} to memref<32x4x16x16xf16
// RECEIVER: %[[PCAST:.*]] = memref.memory_space_cast %[[ROOT]]
// RECEIVER: %[[FLAT:.*]] = memref.view %[[PCAST]]{{.*}} to memref<65536xf8E4M3FN
// RECEIVER: %[[P:.*]] = memref.reinterpret_cast %[[FLAT]]
// RECEIVER-SAME: strides: [4096, 512, 32, 1]
// RECEIVER-NOT: memref.alloc
// RECEIVER: hivm.hir.custom
// RECEIVER-SAME: ins(%[[SCORE]],
// RECEIVER-SAME: outs(%[[P]],
// RECEIVER-SAME: memref<64xf16>, memref<64xf32>
// RECEIVER-NOT: memref.alloc
// RECEIVER: return
func.func @selected(%cond: i1, %other: i1, %external: memref<32x4x16x16xf16, #hivm.address_space<ub>>, %m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %b {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %c1 step %c1 {
  %s = scf.if %cond -> tensor<32x4x16x16xf16> {
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
    %ac = memref.memory_space_cast %a : memref<32x4x16x16xf16, #hivm.address_space<ub>> to memref<32x4x16x16xf16>
    %at = bufferization.to_tensor %ac restrict writable : memref<32x4x16x16xf16>
    scf.yield %at : tensor<32x4x16x16xf16>
  } else {
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 7
    %bc = memref.memory_space_cast %b : memref<32x4x16x16xf16, #hivm.address_space<ub>> to memref<32x4x16x16xf16>
    %bt = bufferization.to_tensor %bc restrict writable : memref<32x4x16x16xf16>
    scf.yield %bt : tensor<32x4x16x16xf16>
  }
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
    scf.yield
  }
  return
}
//--- external.mlir
func.func @selected(%cond: i1, %other: i1, %external: memref<32x4x16x16xf16, #hivm.address_space<ub>>, %m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %b {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %slot = scf.if %cond -> memref<32x4x16x16xf16, #hivm.address_space<ub>> {
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  } else {
    scf.yield %external : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  }
  %s = bufferization.to_tensor %slot restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}
//--- same-root.mlir
func.func @selected(%cond: i1, %other: i1, %external: memref<32x4x16x16xf16, #hivm.address_space<ub>>, %m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %b {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %slot = scf.if %cond -> memref<32x4x16x16xf16, #hivm.address_space<ub>> {
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  } else {
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  }
  %s = bufferization.to_tensor %slot restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}
//--- same-id.mlir
func.func @selected(%cond: i1, %other: i1, %external: memref<32x4x16x16xf16, #hivm.address_space<ub>>, %m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %b {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %slot = scf.if %cond -> memref<32x4x16x16xf16, #hivm.address_space<ub>> {
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  } else {
    scf.yield %b : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  }
  %s = bufferization.to_tensor %slot restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}
//--- missing-mark.mlir
func.func @selected(%cond: i1, %other: i1, %external: memref<32x4x16x16xf16, #hivm.address_space<ub>>, %m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %slot = scf.if %cond -> memref<32x4x16x16xf16, #hivm.address_space<ub>> {
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  } else {
    scf.yield %b : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  }
  %s = bufferization.to_tensor %slot restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}
//--- capture.mlir
func.func private @capture(memref<32x4x16x16xf16, #hivm.address_space<ub>>)
func.func @selected(%cond: i1, %other: i1, %external: memref<32x4x16x16xf16, #hivm.address_space<ub>>, %m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %b {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  func.call @capture(%a) : (memref<32x4x16x16xf16, #hivm.address_space<ub>>) -> ()
  %slot = scf.if %cond -> memref<32x4x16x16xf16, #hivm.address_space<ub>> {
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  } else {
    scf.yield %b : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  }
  %s = bufferization.to_tensor %slot restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}
//--- post-root-alias.mlir
func.func @selected(%cond: i1, %other: i1, %external: memref<32x4x16x16xf16, #hivm.address_space<ub>>, %m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %b {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %slot = scf.if %cond -> memref<32x4x16x16xf16, #hivm.address_space<ub>> {
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  } else {
    scf.yield %b : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  }
  %s = bufferization.to_tensor %slot restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  %old = memref.load %a[%c0, %c0, %c0, %c0] : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  memref.store %old, %mn[%c0] : memref<64xf16>
  return
}
//--- post-selected-alias.mlir
func.func @selected(%cond: i1, %other: i1, %external: memref<32x4x16x16xf16, #hivm.address_space<ub>>, %m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %b {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %slot = scf.if %cond -> memref<32x4x16x16xf16, #hivm.address_space<ub>> {
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  } else {
    scf.yield %b : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  }
  %s = bufferization.to_tensor %slot restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  %old = memref.load %slot[%c0, %c0, %c0, %c0] : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  memref.store %old, %mn[%c0] : memref<64xf16>
  return
}
//--- other-selector.mlir
func.func @selected(%cond: i1, %other: i1, %external: memref<32x4x16x16xf16, #hivm.address_space<ub>>, %m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %b {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %slot = scf.if %cond -> memref<32x4x16x16xf16, #hivm.address_space<ub>> {
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  } else {
    scf.yield %b : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  }
  %different = scf.if %other -> memref<32x4x16x16xf16, #hivm.address_space<ub>> {
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  } else {
    scf.yield %b : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  }
  %s = bufferization.to_tensor %slot restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  %old = memref.load %different[%c0, %c0, %c0, %c0] : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  memref.store %old, %mn[%c0] : memref<64xf16>
  return
}
//--- branch-call.mlir
func.func private @capture(memref<32x4x16x16xf16, #hivm.address_space<ub>>)
func.func @selected(%cond: i1, %other: i1, %external: memref<32x4x16x16xf16, #hivm.address_space<ub>>, %m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %b {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %slot = scf.if %cond -> memref<32x4x16x16xf16, #hivm.address_space<ub>> {
    func.call @capture(%a) : (memref<32x4x16x16xf16, #hivm.address_space<ub>>) -> ()
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  } else {
    scf.yield %b : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  }
  %s = bufferization.to_tensor %slot restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}
//--- wrong-shape.mlir
func.func @selected(%cond: i1, %other: i1, %external: memref<32x4x16x16xf16, #hivm.address_space<ub>>, %m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %wrong = memref.alloc() : memref<32768xf16, #hivm.address_space<ub>>
  %b = memref.reinterpret_cast %wrong to offset: [0], sizes: [32, 4, 16, 16], strides: [1024, 256, 16, 1] : memref<32768xf16, #hivm.address_space<ub>> to memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %b {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %slot = scf.if %cond -> memref<32x4x16x16xf16, #hivm.address_space<ub>> {
    scf.yield %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  } else {
    scf.yield %b : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  }
  %s = bufferization.to_tensor %slot restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}
