// REQUIRES: asserts
// RUN: split-file %s %t
// RUN: bishengir-opt %t/legacy-success.mlir --hacc-append-device-spec=target=Ascend950PR_9579 --hivm-plan-memory -debug-only=hivm-plan-memory 2>&1 | FileCheck %s --check-prefix=SUCCESS
// RUN: bishengir-opt %t/graph-rescue.mlir --hacc-append-device-spec=target=Ascend950PR_9579 --hivm-plan-memory -debug-only=hivm-plan-memory 2>&1 | FileCheck %s --check-prefix=GRAPH
// RUN: not bishengir-opt %t/all-fail.mlir --hacc-append-device-spec=target=Ascend950PR_9579 --hivm-plan-memory -debug-only=hivm-plan-memory 2>&1 | FileCheck %s --check-prefix=FAIL
// RUN: not bishengir-opt %t/candidate-fail.mlir --hacc-append-device-spec=target=Ascend950PR_9579 --hivm-plan-memory -debug-only=hivm-plan-memory 2>&1 | FileCheck %s --check-prefix=CANDIDATE
// RUN: not bishengir-opt %t/non-ub-candidate-fail.mlir --hacc-append-device-spec=target=Ascend950PR_9579 --hivm-plan-memory -debug-only=hivm-plan-memory 2>&1 | FileCheck %s --check-prefix=NON-UB

// NON-UB: Memory planning attempt 2/3 (local inplace + DSATUR, policy 1)
// NON-UB-NOT: [LocalInplace]
// NON-UB-NOT: [DSATUR]
// NON-UB: ub overflow

// CANDIDATE: Memory planning attempt 1/3 (legacy inplace, policy 1)
// CANDIDATE-NOT: [DSATUR]
// CANDIDATE: Memory planning attempt 2/3 (local inplace + DSATUR, policy 1)
// CANDIDATE: [LocalInplace] op={{[0-9]+}} candidates=1 {{.*}}selected=1
// CANDIDATE: [DSATUR] graph nodes=2
// CANDIDATE: [DSATUR-Select] step=0
// CANDIDATE: Memory planning attempt 3/3 (local inplace + DSATUR, policy 2)
// CANDIDATE: ub overflow

// SUCCESS: Memory planning attempt 1/3 (legacy inplace, policy 1)
// SUCCESS-NOT: Memory planning attempt 2/
// SUCCESS-NOT: [LocalInplace]
// SUCCESS-NOT: [DSATUR]

// GRAPH: Memory planning attempt 1/3 (legacy inplace, policy 1)
// GRAPH-NOT: [DSATUR]
// GRAPH: Memory planning attempt 2/3 (local inplace + DSATUR, policy 1)
// GRAPH: [DSATUR] graph nodes=6
// GRAPH: [DSATUR-Select] step=0
// GRAPH-NOT: Memory planning attempt 3/
// GRAPH-NOT: ub overflow
// GRAPH: func.func @graph_retry
// GRAPH: hivm.hir.pointer_cast(%[[SHARED:[[:alnum:]_]+]]) : memref<28672xf32, #hivm.address_space<ub>>
// GRAPH: hivm.hir.pointer_cast(%[[SHARED]]) : memref<32768xf32, #hivm.address_space<ub>>

// FAIL: Memory planning attempt 1/4 (legacy inplace, policy 1)
// FAIL: Memory planning attempt 2/4 (local inplace + DSATUR, policy 1)
// FAIL: Disabled MultiBuffer in AIV function by removing all multiBuffer attrs as a retry fallback
// FAIL: Memory planning attempt 3/4 (local inplace + DSATUR, policy 2)
// FAIL: Memory planning attempt 4/4 (local inplace + DSATUR, policy 3)
// FAIL-NOT: Memory planning attempt 5/
// FAIL: ub overflow

//--- legacy-success.mlir
func.func @legacy_success(%input: memref<64xf32, #hivm.address_space<gm>>) -> f32 attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vf_mode = #hivm.vf_mode<SIMD>} {
  %c0 = arith.constant 0 : index
  %buffer = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
  hivm.hir.load ins(%input : memref<64xf32, #hivm.address_space<gm>>) outs(%buffer : memref<64xf32, #hivm.address_space<ub>>)
  %value = memref.load %buffer[%c0] : memref<64xf32, #hivm.address_space<ub>>
  return %value : f32
}

//--- graph-rescue.mlir
// Legacy placement fragments UB while %b1 stays live across both large
// buffers. DSATUR reorders the entries so the two large buffers share space.
func.func @graph_retry() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vf_mode = #hivm.vf_mode<SIMD>} {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %b0 = memref.alloc() : memref<28672xf32, #hivm.address_space<ub>>
  memref.store %zero, %b0[%c0] : memref<28672xf32, #hivm.address_space<ub>>
  %b1 = memref.alloc() : memref<8192xf32, #hivm.address_space<ub>>
  memref.store %zero, %b1[%c0] : memref<8192xf32, #hivm.address_space<ub>>
  %b2 = memref.alloc() : memref<16384xf32, #hivm.address_space<ub>>
  memref.store %zero, %b2[%c0] : memref<16384xf32, #hivm.address_space<ub>>
  %v2 = memref.load %b2[%c0] : memref<16384xf32, #hivm.address_space<ub>>
  %v0 = memref.load %b0[%c0] : memref<28672xf32, #hivm.address_space<ub>>
  %b3 = memref.alloc() : memref<16384xf32, #hivm.address_space<ub>>
  memref.store %zero, %b3[%c0] : memref<16384xf32, #hivm.address_space<ub>>
  %b4 = memref.alloc() : memref<4096xf32, #hivm.address_space<ub>>
  memref.store %zero, %b4[%c0] : memref<4096xf32, #hivm.address_space<ub>>
  %v3 = memref.load %b3[%c0] : memref<16384xf32, #hivm.address_space<ub>>
  %b5 = memref.alloc() : memref<32768xf32, #hivm.address_space<ub>>
  memref.store %zero, %b5[%c0] : memref<32768xf32, #hivm.address_space<ub>>
  %v4 = memref.load %b4[%c0] : memref<4096xf32, #hivm.address_space<ub>>
  %v5 = memref.load %b5[%c0] : memref<32768xf32, #hivm.address_space<ub>>
  %v1 = memref.load %b1[%c0] : memref<8192xf32, #hivm.address_space<ub>>
  return
}

//--- all-fail.mlir
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @all_fail(%input: memref<65536xf32, #hivm.address_space<gm>>) -> f32 attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vf_mode = #hivm.vf_mode<SIMD>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant 0.0 : f32
    %result = scf.for %i = %c0 to %c1 step %c1 iter_args(%previous = %zero) -> f32 {
      %buffer = memref.alloc() : memref<65536xf32, #hivm.address_space<ub>>
      annotation.mark %buffer {hivm.multi_buffer = 2 : i32} : memref<65536xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%input : memref<65536xf32, #hivm.address_space<gm>>) outs(%buffer : memref<65536xf32, #hivm.address_space<ub>>)
      %value = memref.load %buffer[%c0] : memref<65536xf32, #hivm.address_space<ub>>
      scf.yield %value : f32
    }
    return %result : f32
  }

  func.func @cube() attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    return
  }
}

//--- candidate-fail.mlir
func.func @candidate_fail(%input: memref<65536xf32, #hivm.address_space<gm>>) -> f32 attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vf_mode = #hivm.vf_mode<SIMD>} {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  // This buffer alone exceeds UB, so every policy must fail. The small
  // vector operation still exercises candidate enumeration and selection.
  %huge = memref.alloc() : memref<65536xf32, #hivm.address_space<ub>>
  hivm.hir.load ins(%input : memref<65536xf32, #hivm.address_space<gm>>) outs(%huge : memref<65536xf32, #hivm.address_space<ub>>)
  %a = memref.alloc() : memref<1xf32, #hivm.address_space<ub>>
  %b = memref.alloc() : memref<1xf32, #hivm.address_space<ub>>
  memref.store %zero, %a[%c0] : memref<1xf32, #hivm.address_space<ub>>
  hivm.hir.vadd ins(%a, %a : memref<1xf32, #hivm.address_space<ub>>, memref<1xf32, #hivm.address_space<ub>>) outs(%b : memref<1xf32, #hivm.address_space<ub>>)
  %small = memref.load %b[%c0] : memref<1xf32, #hivm.address_space<ub>>
  %large = memref.load %huge[%c0] : memref<65536xf32, #hivm.address_space<ub>>
  %result = arith.addf %small, %large : f32
  return %result : f32
}

//--- non-ub-candidate-fail.mlir
func.func @non_ub_candidate_fail(%input: memref<65536xf32, #hivm.address_space<gm>>) -> f32 attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vf_mode = #hivm.vf_mode<SIMD>} {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  // This buffer alone exceeds UB, so every policy must fail. The small
  // vector operation still exercises candidate enumeration and selection.
  %huge = memref.alloc() : memref<65536xf32, #hivm.address_space<ub>>
  hivm.hir.load ins(%input : memref<65536xf32, #hivm.address_space<gm>>) outs(%huge : memref<65536xf32, #hivm.address_space<ub>>)
  %a = memref.alloc() : memref<1xf32, #hivm.address_space<cbuf>>
  %b = memref.alloc() : memref<1xf32, #hivm.address_space<cbuf>>
  memref.store %zero, %a[%c0] : memref<1xf32, #hivm.address_space<cbuf>>
  hivm.hir.vadd ins(%a, %a : memref<1xf32, #hivm.address_space<cbuf>>, memref<1xf32, #hivm.address_space<cbuf>>) outs(%b : memref<1xf32, #hivm.address_space<cbuf>>)
  %small = memref.load %b[%c0] : memref<1xf32, #hivm.address_space<cbuf>>
  %large = memref.load %huge[%c0] : memref<65536xf32, #hivm.address_space<ub>>
  %result = arith.addf %small, %large : f32
  return %result : f32
}
