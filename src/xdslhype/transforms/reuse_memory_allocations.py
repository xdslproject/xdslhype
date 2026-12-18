from xdsl.dialects import builtin, scf, memref, arith, llvm, func, affine
from xdsl.context import Context
from xdsl.ir import Block, Region
from xdsl.passes import ModulePass
from xdsl.rewriter import InsertPoint
from xdsl.builder import Builder
from dataclasses import dataclass
from xdsl.ir import Operation, SSAValue, BlockArgument

def op_is_in_loop(op: Operation) -> bool:
    temporary_op = op
    while (temporary_op.parent is not None):
        temporary_op = temporary_op.parent
        if isinstance(temporary_op, (scf.ForOp, affine.ForOp)):
            return True
    return False

def loop_contains_memref_allocation(op: scf.ForOp | affine.ForOp) -> bool:
    for nested_op in op.walk():
        if isinstance(nested_op, memref.AllocOp):
            return True
    return False

def determine_max_live_memrefs(op: builtin.ModuleOp):
    live_memrefs: set[SSAValue] = set()
    allocated_memrefs: set[SSAValue] = set()
    max_live_memrefs = 0
    memref_type = None

    for nested_op in op.walk():
        if isinstance(nested_op, memref.AllocOp):
            if not op_is_in_loop(nested_op):
                for result in nested_op.results:
                    allocated_memrefs.add(result)
                    memref_type = result.type

    for nested_op in op.walk(reverse=True):
        # Here we are interested in which outer memrefs are being allocated
        if isinstance(nested_op, memref.AllocOp) and not op_is_in_loop(nested_op):
            for result in nested_op.results:
                live_memrefs.discard(result)

        # Here we are interested in which outer memrefs are being accessed
        if isinstance(nested_op, (scf.ParallelOp, affine.ParallelOp, affine.ForOp)):
            is_innermost_loop = True
            for loop_op in nested_op.body.blocks[0].ops:
                if isinstance(loop_op, (scf.ParallelOp, affine.ParallelOp, affine.ForOp, memref.AllocOp, memref.DeallocOp)):
                    is_innermost_loop = False

            if is_innermost_loop:
                for loop_op in nested_op.body.blocks[0].ops:
                    if isinstance(loop_op, (memref.LoadOp, affine.LoadOp)):
                        for operand in loop_op.operands:
                            if operand.type == memref_type:
                                live_memrefs.add(operand)

        current_live_memrefs = len(live_memrefs)
        if current_live_memrefs > max_live_memrefs:
            max_live_memrefs = current_live_memrefs

    return max_live_memrefs, allocated_memrefs

def collect_dependencies(val: SSAValue, op_dependencies: list[Operation], visited_ops: set[Operation]):
    if isinstance(val, BlockArgument):
        return

    op = val.owner
    if isinstance(op, Operation) and op not in visited_ops and not isinstance(op, llvm.GEPOp):
        visited_ops.add(op)
        for operand in op.operands:
            collect_dependencies(operand, op_dependencies, visited_ops)
        op_dependencies.append(op)
    

def create_cloned_dependency_ops(val: SSAValue):
    dependencies: list[Operation] = []
    visited_ops: set[Operation] = set()
    collect_dependencies(val, dependencies, visited_ops)

    value_mapper: dict[SSAValue, SSAValue] = {}
    cloned_ops: list[Operation] = []
    for nested_op in dependencies:
        cloned_ops.append(nested_op.clone(value_mapper=value_mapper))
        for old_res, new_res in zip(nested_op.results, cloned_ops[-1].results):
            value_mapper[old_res] = new_res

    return cloned_ops

@dataclass(frozen=True)
class ResuseMemoryAllocations(ModulePass):
    name = "reuse-memref-allocations"
    max_allocation_size: int

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        max_live_memrefs, allocated_memrefs = determine_max_live_memrefs(op)
        if max_live_memrefs == 0:
            return
        
        # Create new memory allocations
        example_outer_allocation = None
        for nested_op in op.walk():
            if isinstance(nested_op, memref.AllocOp) and not op_is_in_loop(nested_op):
                example_outer_allocation = nested_op
                break

        memrefs_are_flattened = True
        example_inner_allocation_loop = None
        example_affine_loop = None

        for nested_op in op.walk():
            if isinstance(nested_op, (scf.ForOp, affine.ForOp)) and loop_contains_memref_allocation(nested_op):
                example_inner_allocation_loop = nested_op
                memrefs_are_flattened = False
                break

        size_constant_integer = arith.ConstantOp(builtin.IntegerAttr(self.max_allocation_size, 64))
        size_constant_index = arith.IndexCastOp(size_constant_integer.result, builtin.IndexType())
        allocation: list[Operation] = [size_constant_integer, size_constant_index]

        scratchpad_memrefs: list[SSAValue] = []

        memref_type = None
        for _ in range(max_live_memrefs):
            if memrefs_are_flattened:
                assert(isinstance(example_outer_allocation, memref.AllocOp))
                memref_type = example_outer_allocation.memref.type
                outer_size = example_outer_allocation.operands[0]
                inner_size = size_constant_index.result
                outer_size_dependencies = create_cloned_dependency_ops(outer_size)
                allocation_op = memref.AllocOp([outer_size_dependencies[-1].results[0], inner_size], [], memref_type)
                allocation.extend(outer_size_dependencies + [allocation_op])
                scratchpad_memrefs.append(allocation_op.memref)
            else:
                assert(isinstance(example_outer_allocation, memref.AllocOp))
                assert(isinstance(example_inner_allocation_loop, affine.ForOp))
                memref_type = example_outer_allocation.memref.type
                inner_memref_type = memref_type.element_type

                step_dependencies = []

                lower_bound_dependencies: list[Operation] = []
                lower_bound_operands: list[SSAValue] = []
                for operand in example_inner_allocation_loop.lowerBoundOperands:
                    operand_dependencies = create_cloned_dependency_ops(operand)
                    lower_bound_dependencies.extend(operand_dependencies)
                    lower_bound_operands.append(
                        operand_dependencies[-1].results[0]
                        if operand_dependencies
                        else operand
                    )

                upper_bound_dependencies: list[Operation] = []
                upper_bound_operands: list[SSAValue] = []
                for operand in example_inner_allocation_loop.upperBoundOperands:
                    operand_dependencies = create_cloned_dependency_ops(operand)
                    upper_bound_dependencies.extend(operand_dependencies)
                    upper_bound_operands.append(
                        operand_dependencies[-1].results[0]
                        if operand_dependencies
                        else operand
                    )

                outer_allocation_dependencies: list[Operation] = []
                outer_allocation_operands: list[SSAValue] = []
                for operand in example_outer_allocation.operands:
                    operand_dependencies = create_cloned_dependency_ops(operand)
                    outer_allocation_dependencies.extend(operand_dependencies)
                    outer_allocation_operands.append(
                        operand_dependencies[-1].results[0]
                        if operand_dependencies
                        else operand
                    )
                outer_allocation = memref.AllocOp(
                    outer_allocation_operands, [], memref_type
                )
                scratchpad_memrefs.append(outer_allocation.memref)

                inner_allocation_loop_body = Block(arg_types=[builtin.IndexType()])
                inner_allocation = memref.AllocOp(
                    [size_constant_index.result], [], inner_memref_type
                )
                inner_allocation_loop_body.add_op(inner_allocation)
                inner_allocation_loop_body.add_op(
                    memref.StoreOp.get(
                        inner_allocation.memref,
                        outer_allocation.memref,
                        [inner_allocation_loop_body.args[0]],
                    )
                )
                inner_allocation_loop_body.add_op(affine.YieldOp.get())

                inner_allocation_loop = affine.ForOp.from_region(
                    lower_bound_operands,
                    upper_bound_operands,
                    [],
                    [],
                    example_inner_allocation_loop.lowerBoundMap,
                    example_inner_allocation_loop.upperBoundMap,
                    Region(inner_allocation_loop_body),
                    example_inner_allocation_loop.step,
                )
                example_affine_loop = inner_allocation_loop

                allocation.extend(
                    lower_bound_dependencies + 
                    upper_bound_dependencies +
                    step_dependencies +
                    outer_allocation_dependencies +
                    [
                        outer_allocation,
                        inner_allocation_loop,
                    ]
                )
        
        insert_point = None
        for nested_op in op.walk():
            if isinstance(nested_op, builtin.UnrealizedConversionCastOp):
                insert_point = nested_op

        assert(insert_point is not None)
        builder = Builder(InsertPoint.after(insert_point))
        for nested_op in allocation:
            builder.insert(nested_op)


        inuse_memrefs: dict[SSAValue, SSAValue] = dict()
        assert(memref_type is not None)
        # Replace existing memref references with new ones
        for nested_op in op.walk(reverse=True):
            if isinstance(nested_op, (scf.ParallelOp, affine.ForOp)):
                is_innermost_loop = True
                for loop_op in nested_op.body.blocks[0].ops:
                    if isinstance(loop_op, (scf.ParallelOp, affine.ForOp, affine.ParallelOp)):
                        is_innermost_loop = False
    
                if is_innermost_loop:
                    for innermost_op in nested_op.walk():
                        if isinstance(innermost_op, (memref.LoadOp, affine.LoadOp)):
                            if innermost_op.memref.type == memref_type and innermost_op.memref in allocated_memrefs:
                                for _, scratchpad_memref in enumerate(scratchpad_memrefs):
                                    if scratchpad_memref not in inuse_memrefs.keys() and scratchpad_memref not in inuse_memrefs.values():
                                        inuse_memrefs.update({scratchpad_memref: innermost_op.memref})
                                        innermost_op.memref.replace_all_uses_with(scratchpad_memref)
                                        break

                                #scratchpad_memref = available_scratchpad_memrefs.get()
                        elif isinstance(innermost_op, (memref.StoreOp, affine.StoreOp)):
                            if innermost_op.memref.type == memref_type and innermost_op.memref in allocated_memrefs:
                                #for scratchpad_memref in scratchpad_memrefs:
                                    #if scratchpad_memref not in inuse_memrefs:
                                innermost_op.memref.replace_all_uses_with(scratchpad_memrefs[0])
                                        #inuse_memrefs.add(scratchpad_memref)
            elif isinstance(nested_op, memref.AllocOp) and nested_op.memref.type == memref_type:
                key_to_delete = None
                for key, value in inuse_memrefs.items():
                    if key == nested_op.memref or value == nested_op.memref:
                        key_to_delete = key
                if key_to_delete is not None:
                    del inuse_memrefs[key_to_delete]
        


        # Delete all unnecessary allocs and deallocs
        num_fors = 0
        num_allocs = 0
        for nested_op in op.walk():
            if isinstance(nested_op, (scf.ForOp, affine.ForOp)):
                for inner_op in nested_op.walk():
                    if isinstance(inner_op, (memref.AllocOp, memref.DeallocOp)):
                        num_fors = num_fors + 1
                        if num_fors > max_live_memrefs:
                            nested_op.detach()
                            nested_op.erase()
            if isinstance(nested_op, memref.AllocOp) and nested_op.memref.type == memref_type:
                num_allocs = num_allocs + 1
                if num_allocs > max_live_memrefs:
                    nested_op.detach()
                    nested_op.erase()
            if isinstance(nested_op, memref.DeallocOp) and nested_op.parent is not None:
                nested_op.detach()
                nested_op.erase()

        # Create deallocs for scratchpad memrefs
        for nested_op in op.walk():
            if isinstance(nested_op, func.ReturnOp):
                insert_point = nested_op
        builder = Builder(InsertPoint.before(insert_point))
        if not memrefs_are_flattened:
            assert(example_affine_loop is not None)
            for scratchpad_memref in scratchpad_memrefs:
                inner_deallocation_loop_body = Block(arg_types=[builtin.IndexType()])
                inner_memref = memref.LoadOp.get(
                    scratchpad_memref, [inner_deallocation_loop_body.args[0]]
                )
                inner_deallocation = memref.DeallocOp.get(inner_memref.results[0])
                inner_deallocation_loop_body.add_op(inner_memref)
                inner_deallocation_loop_body.add_op(inner_deallocation)
                inner_deallocation_loop_body.add_op(affine.YieldOp.get())
                inner_deallocation_loop = affine.ForOp.from_region(
                    example_affine_loop.lowerBoundOperands,
                    example_affine_loop.upperBoundOperands,
                    [],
                    [],
                    example_affine_loop.lowerBoundMap,
                    example_affine_loop.upperBoundMap,
                    Region(inner_deallocation_loop_body),
                    example_affine_loop.step,
                )
                builder.insert(inner_deallocation_loop)
        for scratchpad_memref in scratchpad_memrefs:
            builder.insert(memref.DeallocOp.get(scratchpad_memref))