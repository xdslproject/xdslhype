from dataclasses import dataclass
from xdsl.passes import ModulePass
from xdsl.context import Context
from xdsl.ir import Operation, Attribute
from xdsl.dialects import builtin, func, arith, memref, affine
from xdsl.pattern_rewriter import PatternRewriter, PatternRewriteWalker, RewritePattern, op_type_rewrite_pattern
from xdsl.builder import Builder
from xdsl.rewriter import InsertPoint

class FMaxCallRewritePattern(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: Operation, rewriter: PatternRewriter):
        if isinstance(op, func.CallOp):
            if op.callee == builtin.SymbolRefAttr("fmax"):
                rewriter.replace(op, arith.MaximumfOp(op.arguments[0], op.arguments[1]))
            if op.callee == builtin.SymbolRefAttr("fmin"):
                rewriter.replace(op, arith.MinimumfOp(op.arguments[0], op.arguments[1]))
        if isinstance(op, func.FuncOp):
            if op.sym_name.data == "fmax":
                rewriter.erase(op)
            if op.sym_name.data == "fmin":
                rewriter.erase(op)


class MemRefArgumentTypeRewritePattern(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: Operation, rewriter: PatternRewriter):
        if not isinstance(op, func.FuncOp):
            return

        memref_type = builtin.MemRefType(
            builtin.Float64Type(), [builtin.DYNAMIC_INDEX]
        )
        strided_memref_type = builtin.MemRefType(
            builtin.Float64Type(),
            [builtin.DYNAMIC_INDEX],
            builtin.StridedLayoutAttr([1], offset=None),
        )
        if op.is_declaration:
            input_types = list(op.function_type.inputs.data)
            for index, input_type in enumerate(input_types):
                if input_type == memref_type:
                    input_types[index] = strided_memref_type
            if input_types != list(op.function_type.inputs.data):
                op.properties["function_type"] = builtin.FunctionType.from_lists(
                    input_types, op.function_type.outputs.data
                )
        else:
            for argument in op.args:
                if argument.type == memref_type:
                    op.replace_argument_type(argument, strided_memref_type, rewriter)


class I32ArgumentTypeRewritePattern(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: Operation, rewriter: PatternRewriter):
        if not isinstance(op, func.FuncOp):
            return

        if op.is_declaration:
            input_types = list(op.function_type.inputs.data)
            for index, input_type in enumerate(input_types):
                if input_type == builtin.i32:
                    input_types[index] = builtin.i64
            if input_types != list(op.function_type.inputs.data):
                op.properties["function_type"] = builtin.FunctionType.from_lists(
                    input_types, op.function_type.outputs.data
                )
        else:
            for argument in op.args:
                if argument.type == builtin.i32:
                    argument_index = argument.index
                    argument_name = argument.name_hint
                    op.replace_argument_type(argument, builtin.i64, rewriter)
                    widened_argument = op.args[argument_index]
                    truncation = arith.TruncIOp(widened_argument, builtin.i32)
                    if argument_name is not None:
                        truncation.result.name_hint = f"{argument_name}_i32"

                    block = op.body.block
                    first_op = block.first_op
                    if first_op is None:
                        block.add_op(truncation)
                    else:
                        block.insert_op_before(truncation, first_op)
                    widened_argument.replace_uses_with_if(
                        truncation.result,
                        lambda use: use.operation is not truncation,
                    )


def replace_global_ops(op: builtin.ModuleOp, additional_files: tuple[str, ...]) -> None:
    # The constants should be loaded from the generated abstract solver header file.
    # constant_file is the filepath, and is of the form Abstract{{SOLVER_NAME}}.h

    # Step 1: Load constant data from solver into dictionary
    # Check for any enum definitions at the same time
    constant_values: dict[str, str] = {}
    constant_types: dict[str, str] = {}
    enums: dict[str, list[str]] = {}
    for constant_file in additional_files:
        with open(constant_file) as file:
            for line in file:
                line = line.strip().strip(";")
                if "static constexpr" in line:
                    split_line = line.split(" ")
                    static_index = 0
                    while split_line[static_index] != "static":
                        static_index += 1
                    constant_type = split_line[static_index + 2]
                    name = split_line[static_index + 3]
                    value = split_line[static_index + 5]
                    constant_values[name] = value
                    constant_types[name] = constant_type
                if "enum class" in line:
                    split_line = line.split(" ")
                    enum_name = split_line[-2]
                    options: list[str] = []
                    for enum_line in file:
                        if "}" in enum_line:
                            break
                        options.append(enum_line.strip().strip(","))
                    enums[enum_name] = options

    names_to_type_map: dict[str, Attribute] = {}

    # Step 2: Identify which global ops have to be replaced, and erase them
    for nested_op in op.walk():
        if isinstance(nested_op, memref.GlobalOp):
            name = nested_op.sym_name.data
            constant_type = nested_op.type.element_type
            names_to_type_map[name] = constant_type
            nested_op.detach()
            nested_op.erase()

    # Step 3: Replace loading of global ops with the constant data
    ops_to_remove = []
    for get_global_op in op.walk():
        if isinstance(get_global_op, memref.GetGlobalOp):
            load_ops = [use.operation for use in get_global_op.results[0].uses]

            builder = Builder(InsertPoint.before(get_global_op))
            name = get_global_op.name_.string_value()
            constant_type = names_to_type_map[name]
            assert (isinstance(constant_type, (builtin.Float64Type, builtin.IntegerType)))
            if isinstance(constant_type, builtin.Float64Type):
                constant_op = arith.ConstantOp(builtin.FloatAttr(float(constant_values[name]), constant_type), constant_type)
            elif constant_type == builtin.IntegerType(8):
                value = constant_values[name].lower()
                if value == "true":
                    integer_value = 1
                elif value == "false":
                    integer_value = 0
                else:
                    integer_value = int(constant_values[name])
                constant_op = arith.ConstantOp(
                    builtin.IntegerAttr(integer_value, constant_type)
                )
            elif constant_type == builtin.IntegerType(1):
                value = constant_values[name].lower()
                constant_op = arith.ConstantOp(
                    builtin.IntegerAttr.from_bool(value == "true")
                )
            else:
                if ("::" in constant_values[name]):
                    # This must be an enum
                    split_name = constant_values[name].split("::")
                    enum_class = split_name[-2]
                    instance = split_name[-1]
                    assert (enum_class in enums)
                    assert (instance in enums[enum_class])
                    constant_op = arith.ConstantOp(builtin.IntegerAttr(int(enums[enum_class].index(instance)), constant_type))
                else:
                    constant_op = arith.ConstantOp(builtin.IntegerAttr(int(constant_values[name]), constant_type))

            builder.insert(constant_op)

            for load_op in load_ops:
                assert(isinstance(load_op, (affine.LoadOp, memref.LoadOp)))
                load_op.results[0].replace_all_uses_with(constant_op.result)
                ops_to_remove.append(load_op)


            ops_to_remove.append(get_global_op)

    for nested_op in ops_to_remove:
        nested_op.detach()
        nested_op.erase()

@dataclass(frozen=True)
class CleanPolygeistFunctions(ModulePass):
    name = "clean-polygeist-functions"
    external_files: tuple[str, ...]

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        replace_global_ops(op, self.external_files)
        PatternRewriteWalker(FMaxCallRewritePattern()).rewrite_module(op)
        PatternRewriteWalker(MemRefArgumentTypeRewritePattern()).rewrite_module(op)
        PatternRewriteWalker(I32ArgumentTypeRewritePattern()).rewrite_module(op)
