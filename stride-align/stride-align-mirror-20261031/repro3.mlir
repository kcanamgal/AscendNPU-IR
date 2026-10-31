// No select at all: %b escapes through a one-sided scf.if, and the if RESULT
// is then written. findWriteOp cannot see that write (scf.yield is neither
// view-like nor a memory-effect op), so no write-back to the aligned buffer.
module attributes {
  hacc.target = #hacc.target<"Ascend950PR_9579">,
  hivm.module_core_type = #hivm.module_core_type<AIV>
} {
  func.func @if_result_written(%x: i1,
      %a: memref<16x128xi1, #hivm.address_space<ub>>,
      %c: memref<16x128xi1, #hivm.address_space<ub>>)
      attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %b = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>
    annotation.mark %b {
      hivm.stride_align_dims = array<i32: 1>,
      hivm.stride_align_value_in_byte = array<i32: 32>
    } : memref<16x128xi1, #hivm.address_space<ub>>
    %other = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>
    %r = scf.if %x -> (memref<16x128xi1, #hivm.address_space<ub>>) {
      scf.yield %b : memref<16x128xi1, #hivm.address_space<ub>>
    } else {
      scf.yield %other : memref<16x128xi1, #hivm.address_space<ub>>
    }
    // write through the if result
    hivm.hir.copy ins(%a : memref<16x128xi1, #hivm.address_space<ub>>)
                  outs(%r : memref<16x128xi1, #hivm.address_space<ub>>)
    // read %b directly -- propagates onto the aligned subview
    hivm.hir.copy ins(%b : memref<16x128xi1, #hivm.address_space<ub>>)
                  outs(%c : memref<16x128xi1, #hivm.address_space<ub>>)
    return
  }
}
