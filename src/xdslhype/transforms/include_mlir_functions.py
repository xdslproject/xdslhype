from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from xdsl.context import Context
from xdsl.dialects import builtin, func
from xdsl.parser import Parser
from xdsl.passes import ModulePass

import os


@dataclass(frozen=True)
class IncludeMlirFunctions(ModulePass):
    name: ClassVar[str] = "include-mlir-functions"
    mlir_file: str = ""
    filename_being_modified: str = ""

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        if not self.mlir_file:
            raise ValueError("The MLIR file must be specified")

        source = Parser(ctx, Path(self.mlir_file).read_text()).parse_module()
        implementations: dict[str, func.FuncOp] = {}
        for source_op in source.body.block.ops:
            if not isinstance(source_op, func.FuncOp) or source_op.is_declaration:
                continue

            name = source_op.sym_name.data
            if name in implementations:
                raise ValueError(f"Multiple MLIR implementations found for @{name}")
            implementations[name] = source_op

        replacements: list[tuple[func.FuncOp, func.FuncOp, str]] = []
        for target_op in op.body.block.ops:
            if not isinstance(target_op, func.FuncOp) or not target_op.is_declaration:
                continue

            name = target_op.sym_name.data
            implementation = implementations.get(name)
            if implementation is None:
                continue
            if target_op.function_type != implementation.function_type:
                raise ValueError(f"Function signature mismatch for @{name}")
            if self.filename_being_modified == "":
                # If the filename is not available, we add a default suffix to avoid collisions with C++ functions
                replacements.append((target_op, implementation, f"{name}MLIR"))
            else:
                # If the filename is available, we can avoid collisions with other MLIR files
                formatted_filename = os.path.split(self.filename_being_modified)[1].split(".")[0].lower()
                replacements.append((target_op, implementation, f"{name}_{formatted_filename}"))

        replacement_names = {
            declaration.sym_name.data for declaration, _, _ in replacements
        }
        included_names = {new_name for _, _, new_name in replacements}
        collisions = {
            target_op.sym_name.data
            for target_op in op.body.block.ops
            if isinstance(target_op, func.FuncOp)
            and target_op.sym_name.data in included_names
            and target_op.sym_name.data not in replacement_names
        }
        if collisions:
            names = ", ".join(f"@{name}" for name in sorted(collisions))
            raise ValueError(f"Included MLIR function name collision: {names}")

        renamed_functions = {
            declaration.sym_name.data: new_name
            for declaration, _, new_name in replacements
        }
        for declaration, implementation, new_name in replacements:
            block = declaration.parent_block()
            if block is None:
                raise ValueError(
                    f"Declaration @{declaration.sym_name.data} is not in a block"
                )
            included = implementation.clone()
            included.properties["sym_name"] = builtin.StringAttr(new_name)
            block.insert_op_before(included, declaration)
            block.erase_op(declaration)

        for nested_op in op.walk():
            if not isinstance(nested_op, func.CallOp):
                continue
            new_name = renamed_functions.get(nested_op.callee.string_value())
            if new_name is not None:
                nested_op.properties["callee"] = builtin.SymbolRefAttr(new_name)