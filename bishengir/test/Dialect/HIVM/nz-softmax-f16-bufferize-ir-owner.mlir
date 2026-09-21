// RUN: split-file %s %t
// RUN: bishengir-opt %t/local.mlir --one-shot-bufferize | FileCheck %s --check-prefix=LOCAL --implicit-check-not=memref.copy
// RUN: bishengir-opt %t/local.mlir --one-shot-bufferize -hacc-append-device-spec=target=Ascend950PR_9589 -convert-hivm-to-std="mark-libcall-noinline=true" | FileCheck %s --check-prefix=SYMBOL
// RUN: bishengir-opt %t/shared-consumer.mlir --one-shot-bufferize | FileCheck %s --check-prefix=SHARED --implicit-check-not=memref.copy
// RUN: bishengir-opt %t/shared-consumer.mlir --one-shot-bufferize -hacc-append-device-spec=target=Ascend950PR_9589 -convert-hivm-to-std="mark-libcall-noinline=true" | FileCheck %s --check-prefix=SYMBOL
// RUN: bishengir-opt %t/selected-slot-select.mlir --one-shot-bufferize | FileCheck %s --check-prefix=SELECT --implicit-check-not=memref.copy
// RUN: not bishengir-opt %t/local.mlir --one-shot-bufferize="copy-before-write" 2>&1 | FileCheck %s --check-prefix=COPY
// SYMBOL: func.func private @online_softmax_nz_f16_f8e4m3fn
// SYMBOL: call @online_softmax_nz_f16_f8e4m3fn
// COPY: N512 in-place requires an exclusive score
// ROOT: N512 in-place cannot prove an exclusive local score allocation
// ALIGN: N512 in-place byte root requires >=32-byte alignment
// OFFSET: N512 in-place requires a zero-offset score view
// CALL: N512 in-place cannot prove the outlined scale call
// RUN: not bishengir-opt %t/selected_slot.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ROOT
// RUN: not bishengir-opt %t/selected-slot-same-root.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ROOT
// RUN: not bishengir-opt %t/argument.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ROOT
// RUN: not bishengir-opt %t/later_alias.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ROOT
// RUN: not bishengir-opt %t/oversized.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ROOT
// RUN: not bishengir-opt %t/undersized.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ROOT
// RUN: not bishengir-opt %t/unaligned.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ALIGN
// RUN: not bishengir-opt %t/offset.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=OFFSET
// RUN: not bishengir-opt %t/opaque_call.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=CALL

//--- local.mlir
// LOCAL-LABEL: func.func @local32
// LOCAL: %[[ROOT32:.*]] = memref.alloc() {{.*}} : memref<32768xi8>
// LOCAL-NOT: memref.alloc
// LOCAL: memref.view %[[ROOT32]]{{.*}} to memref<32x2x16x16xf16>
// LOCAL-NOT: memref.alloc
// LOCAL: memref.view %[[ROOT32]]{{.*}} to memref<32768xf8E4M3FN>
// LOCAL-NOT: memref.alloc
// LOCAL: strides: [2048, 512, 32, 1]
// LOCAL-NOT: memref.alloc
// LOCAL: hivm.hir.custom
// LOCAL-SAME: memref<32xf16>, memref<32xf32>
// LOCAL-NOT: memref.alloc
// LOCAL: return
func.func @local32(%m: memref<32xf16>, %lut: memref<256xi8>, %mn: memref<32xf16>, %sum: memref<32xf32>) {
  %c0 = arith.constant 0 : index
  %buf = memref.alloc() : memref<32x2x16x16xf16>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x2x16x16xf16>
  %mt = bufferization.to_tensor %m restrict : memref<32xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<32xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<32xf32>
  %p = tensor.empty() : tensor<16x2x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x2x16x16xf16>, tensor<32xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x2x16x32xf8E4M3FN>, tensor<32xf16>, tensor<32xf32>) -> (tensor<16x2x16x32xf8E4M3FN>, tensor<32xf16>, tensor<32xf32>)
  return
}
// LOCAL-LABEL: func.func @local64
// LOCAL: %[[ROOT64:.*]] = memref.alloc() {{.*}} : memref<65536xi8>
// LOCAL-NOT: memref.alloc
// LOCAL: memref.view %[[ROOT64]]{{.*}} to memref<32x4x16x16xf16>
// LOCAL-NOT: memref.alloc
// LOCAL: memref.view %[[ROOT64]]{{.*}} to memref<65536xf8E4M3FN>
// LOCAL-NOT: memref.alloc
// LOCAL: strides: [4096, 512, 32, 1]
// LOCAL-NOT: memref.alloc
// LOCAL: hivm.hir.custom
// LOCAL-SAME: memref<64xf16>, memref<64xf32>
// LOCAL-NOT: memref.alloc
// LOCAL: return
func.func @local64(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %buf = memref.alloc() : memref<32x4x16x16xf16>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}
// LOCAL-LABEL: func.func @local128
// LOCAL: %[[ROOT128:.*]] = memref.alloc() {{.*}} : memref<131072xi8>
// LOCAL-NOT: memref.alloc
// LOCAL: memref.view %[[ROOT128]]{{.*}} to memref<32x8x16x16xf16>
// LOCAL-NOT: memref.alloc
// LOCAL: memref.view %[[ROOT128]]{{.*}} to memref<131072xf8E4M3FN>
// LOCAL-NOT: memref.alloc
// LOCAL: strides: [8192, 512, 32, 1]
// LOCAL-NOT: memref.alloc
// LOCAL: hivm.hir.custom
// LOCAL-SAME: memref<128xf16>, memref<128xf32>
// LOCAL-NOT: memref.alloc
// LOCAL: return
func.func @local128(%m: memref<128xf16>, %lut: memref<256xi8>, %mn: memref<128xf16>, %sum: memref<128xf32>) {
  %c0 = arith.constant 0 : index
  %buf = memref.alloc() : memref<32x8x16x16xf16>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x8x16x16xf16>
  %mt = bufferization.to_tensor %m restrict : memref<128xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<128xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<128xf32>
  %p = tensor.empty() : tensor<16x8x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x8x16x16xf16>, tensor<128xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x8x16x32xf8E4M3FN>, tensor<128xf16>, tensor<128xf32>) -> (tensor<16x8x16x32xf8E4M3FN>, tensor<128xf16>, tensor<128xf32>)
  return
}
// LOCAL-LABEL: func.func @byte_root
// LOCAL: memref.alloc() {{.*}} : memref<65536xi8>
// LOCAL-NOT: memref.alloc
// LOCAL: strides: [4096, 512, 32, 1]
// LOCAL-NOT: memref.alloc
// LOCAL: return
func.func @byte_root(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %raw = memref.alloc() {alignment = 32 : i64} : memref<65536xi8>
  %buf = memref.view %raw[%c0][] : memref<65536xi8> to memref<32x4x16x16xf16>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}
//--- shared-consumer.mlir
// SHARED-LABEL: func.func @shared_consumer
// SHARED: memref.alloc() {{.*}} : memref<65536xi8, #hivm.address_space<ub>>
// SHARED-NOT: memref.alloc
// SHARED: scf.for
// SHARED-NOT: memref.alloc
// SHARED: strides: [4096, 512, 32, 1]
// SHARED-NOT: memref.alloc
// SHARED: hivm.hir.custom
// SHARED-NOT: memref.alloc
// SHARED: return
func.func @shared_consumer(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %buf = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %buf {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %c1 step %c1 {
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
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

//--- selected_slot.mlir
func.func @selected_slot(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<32x4x16x16xf16>
  %b = memref.alloc() : memref<32x4x16x16xf16>
  %cond = arith.constant true
  %buf = scf.if %cond -> memref<32x4x16x16xf16> {
    scf.yield %a : memref<32x4x16x16xf16>
  } else {
    scf.yield %b : memref<32x4x16x16xf16>
  }
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}

//--- argument.mlir
func.func @argument(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>, %buf: memref<32x4x16x16xf16>) {
  %c0 = arith.constant 0 : index
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}

//--- later_alias.mlir
func.func @later_alias(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %buf = memref.alloc() : memref<32x4x16x16xf16>
  %alias = memref.cast %buf : memref<32x4x16x16xf16> to memref<?x4x16x16xf16>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  %old = memref.load %alias[%c0, %c0, %c0, %c0] : memref<?x4x16x16xf16>
  memref.store %old, %mn[%c0] : memref<64xf16>
  return
}

//--- oversized.mlir
func.func @oversized(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %raw = memref.alloc() {alignment = 32 : i64} : memref<131072xi8>
  %buf = memref.view %raw[%c0][] : memref<131072xi8> to memref<32x4x16x16xf16>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}

//--- undersized.mlir
func.func @undersized(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %raw = memref.alloc() {alignment = 32 : i64} : memref<32768xi8>
  %buf = memref.view %raw[%c0][] : memref<32768xi8> to memref<32x4x16x16xf16>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}

//--- unaligned.mlir
func.func @unaligned(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %raw = memref.alloc() {alignment = 16 : i64} : memref<65536xi8>
  %buf = memref.view %raw[%c0][] : memref<65536xi8> to memref<32x4x16x16xf16>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}

//--- offset.mlir
func.func @offset(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %raw = memref.alloc() {alignment = 32 : i64} : memref<65536xi8>
  %buf = memref.view %raw[%c32][] : memref<65536xi8> to memref<32x4x16x16xf16>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}

//--- opaque_call.mlir
func.func private @opaque(memref<32x4x16x16xf16>) -> memref<32x4x16x16xf16>
func.func @opaque_call(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %raw = memref.alloc() : memref<32x4x16x16xf16>
  %buf = func.call @opaque(%raw) : (memref<32x4x16x16xf16>) -> memref<32x4x16x16xf16>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}

//--- selected-slot-select.mlir
// SELECT-LABEL: func.func @selected_slot_select
// SELECT: %[[A:.*]] = memref.alloc() {{.*}} : memref<65536xi8, #hivm.address_space<ub>>
// SELECT: %[[B:.*]] = memref.alloc() {{.*}} : memref<65536xi8, #hivm.address_space<ub>>
// SELECT: %[[SELECTED:.*]] = arith.select %{{.*}}, %[[A]], %[[B]] : memref<65536xi8, #hivm.address_space<ub>>
// SELECT: hivm.hir.custom
func.func @selected_slot_select(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %b {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %cond = arith.constant true
  %buf = arith.select %cond, %a, %b : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}

//--- selected-slot-same-root.mlir
func.func @selected_slot_same_root(%m: memref<64xf16>, %lut: memref<256xi8>, %mn: memref<64xf16>, %sum: memref<64xf32>) {
  %a = memref.alloc() : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  annotation.mark %a {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %cond = arith.constant true
  %buf = arith.select %cond, %a, %a : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf16, #hivm.address_space<ub>>
  %mt = bufferization.to_tensor %m restrict : memref<64xf16>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf16>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf16>, tensor<64xf16>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf16>, tensor<64xf32>)
  return
}
