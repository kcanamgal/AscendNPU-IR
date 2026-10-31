module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @sel_if_shared_buffer(%arg0: i1, %arg1: memref<16x128xi1, #hivm.address_space<ub>>, %arg2: memref<16x128xi1, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %alloc = memref.alloc() : memref<16x256x1xi1, #hivm.address_space<ub>>
    %subview = memref.subview %alloc[0, 0, 0] [16, 128, 1] [1, 1, 1] : memref<16x256x1xi1, #hivm.address_space<ub>> to memref<16x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
    %alloc_0 = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>
    %alloc_1 = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>
    hivm.hir.copy ins(%subview : memref<16x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>) outs(%alloc_1 : memref<16x128xi1, #hivm.address_space<ub>>)
    %0 = arith.select %arg0, %alloc_1, %alloc_0 : memref<16x128xi1, #hivm.address_space<ub>>
    hivm.hir.copy ins(%arg1 : memref<16x128xi1, #hivm.address_space<ub>>) outs(%0 : memref<16x128xi1, #hivm.address_space<ub>>)
    %1 = scf.if %arg0 -> (memref<16x128xi1, #hivm.address_space<ub>>) {
      %alloc_2 = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>
      hivm.hir.copy ins(%subview : memref<16x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>) outs(%alloc_2 : memref<16x128xi1, #hivm.address_space<ub>>)
      scf.yield %alloc_2 : memref<16x128xi1, #hivm.address_space<ub>>
    } else {
      scf.yield %0 : memref<16x128xi1, #hivm.address_space<ub>>
    }
    hivm.hir.copy ins(%1 : memref<16x128xi1, #hivm.address_space<ub>>) outs(%arg2 : memref<16x128xi1, #hivm.address_space<ub>>)
    return
  }
}

