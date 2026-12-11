"""List the distinct external-data locations of the ONNX graph at argv[1].

Other modes:
  --locations-json                 emit exact external-data locations as a JSON array.
  --rewrite OLD NEW [OLD NEW ...]  rewrite external-data locations in place, so a graph
                                   staged at a different depth points at its staged sidecars.
  --precision-report               print every reason the graph is not provably plain fp32:
                                   non-fp32 floating-point element types (weights, inputs,
                                   outputs, inferred intermediates, Cast targets, subgraphs and
                                   local functions), 8/4-bit integer weights, quantization
                                   operators, and values whose type cannot be inferred.
"""
import json
import re
import sys

import onnx
import onnx.inliner

ATTR = onnx.AttributeProto
TENSOR = onnx.TensorProto

QUANTIZATION_OPS = {
    "QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear", "MatMulInteger",
    "ConvInteger", "MatMulNBits", "GatherBlockQuantized", "QAttention", "QGemm",
    "DynamicQuantizeMatMul", "DynamicQuantizeLSTM", "MatMulIntegerToFloat", "QOrderedMatMul",
    "QMoE",
}
REDUCED_TYPE_NAMES = (
    "FLOAT16", "BFLOAT16", "DOUBLE", "COMPLEX64", "COMPLEX128", "FLOAT8E4M3FN",
    "FLOAT8E4M3FNUZ", "FLOAT8E5M2", "FLOAT8E5M2FNUZ", "FLOAT8E8M0", "FLOAT4E2M1",
)
FLOATING_TYPES = {getattr(TENSOR, name): name.lower() for name in REDUCED_TYPE_NAMES if hasattr(TENSOR, name)}
# 8- and 4-bit integer weights in a float graph mean hand-written (de)quantization.
QUANTIZED_WEIGHT_TYPES = {
    getattr(TENSOR, name): name.lower()
    for name in ("INT16", "UINT16", "INT8", "UINT8", "INT4", "UINT4", "INT2", "UINT2")
    if hasattr(TENSOR, name)
}


def sparse_tensors(sparse):
    yield sparse.values
    yield sparse.indices


def sparse_list_tensors(sparses):
    for sparse in sparses:
        yield from sparse_tensors(sparse)


def subgraph_list_tensors(graphs):
    for sub in graphs:
        yield from graph_tensors(sub)


def graph_tensors(graph):
    # Weights can also live in sparse initializers, Constant/attribute tensors and in
    # If/Loop/Scan subgraphs.
    yield from graph.initializer
    yield from sparse_list_tensors(graph.sparse_initializer)
    for node in graph.node:
        for attr in node.attribute:
            yield from attribute_tensors(attr)


ATTRIBUTE_TENSORS = {
    ATTR.TENSOR: lambda attr: [attr.t],
    ATTR.TENSORS: lambda attr: attr.tensors,
    ATTR.SPARSE_TENSOR: lambda attr: sparse_tensors(attr.sparse_tensor),
    ATTR.SPARSE_TENSORS: lambda attr: sparse_list_tensors(attr.sparse_tensors),
    ATTR.GRAPH: lambda attr: graph_tensors(attr.g),
    ATTR.GRAPHS: lambda attr: subgraph_list_tensors(attr.graphs),
}


def attribute_tensors(attr):
    walk = ATTRIBUTE_TENSORS.get(attr.type)
    if walk is not None:
        yield from walk(attr)


def subgraphs_of(nodes):
    for node in nodes:
        for attr in node.attribute:
            for sub in ([attr.g] if attr.type == ATTR.GRAPH else list(attr.graphs)):
                yield from all_graphs(sub)


def all_graphs(graph):
    yield graph
    yield from subgraphs_of(graph.node)


def all_node_lists(model):
    # Graph bodies, their subgraphs, and local function bodies (and their subgraphs).
    for graph in all_graphs(model.graph):
        yield graph.node
    for function in model.functions:
        yield function.node
        for graph in subgraphs_of(function.node):
            yield graph.node


def function_tensors(function):
    for attr in function.attribute_proto:
        yield from attribute_tensors(attr)
    for node in function.node:
        for attr in node.attribute:
            yield from attribute_tensors(attr)


def model_tensors(model):
    yield from graph_tensors(model.graph)
    for function in model.functions:
        yield from function_tensors(function)



def location_entries(tensor):
    return [entry for entry in tensor.external_data if entry.key == "location"]


def external_locations(model):
    # Only a tensor whose data actually lives outside the graph (data_location == EXTERNAL)
    # makes a file a real sidecar; a stale external_data entry on an inline tensor does not.
    locations = (entry.value for tensor in model_tensors(model)
                 if tensor.data_location == onnx.TensorProto.EXTERNAL
                 for entry in location_entries(tensor) if entry.value)
    return list(dict.fromkeys(locations))



def rewrite_locations(model, path, values):
    # Old and new locations travel as separate arguments: a location may itself contain "=".
    if len(values) % 2:
        raise SystemExit("--rewrite needs OLD NEW pairs")
    mapping = dict(zip(values[::2], values[1::2]))
    for tensor in model_tensors(model):
        for entry in location_entries(tensor):
            entry.value = mapping.get(entry.value, entry.value)
    onnx.save(model, path)


def type_elements(type_proto):
    # Element types inside tensors and inside sequence/optional/map/sparse containers.
    kind = type_proto.WhichOneof("value")
    if kind in ("tensor_type", "sparse_tensor_type"):
        yield getattr(type_proto, kind).elem_type
    elif kind in ("sequence_type", "optional_type"):
        yield from type_elements(getattr(type_proto, kind).elem_type)
    elif kind == "map_type":
        yield type_proto.map_type.key_type
        yield from type_elements(type_proto.map_type.value_type)


def graph_value_infos(graph):
    return [*graph.input, *graph.output, *graph.value_info]


def function_attribute_types(model):
    for function in model.functions:
        for node in function.node:
            for attr in node.attribute:
                yield from (tensor.data_type for tensor in attribute_tensors(attr))


def declared_value_types(model):
    for graph in all_graphs(model.graph):
        for info in graph_value_infos(graph):
            yield from type_elements(info.type)


def element_types(model):
    yield from (tensor.data_type for tensor in graph_tensors(model.graph))
    yield from function_attribute_types(model)
    yield from declared_value_types(model)
    for nodes in all_node_lists(model):
        yield from cast_targets(nodes)


STANDARD_DOMAINS = {"", "ai.onnx"}
QUANTIZATION_DOMAINS = STANDARD_DOMAINS | {"com.microsoft"}


def is_standard(node, domains=STANDARD_DOMAINS):
    # Only built-in operators are classified by name; a local function or custom op that
    # happens to be called QLinearFoo or CastSomething is judged by its body instead.
    return node.domain in domains


def cast_targets(nodes):
    for node in nodes:
        if is_standard(node) and node.op_type == "Cast":
            yield from (attr.i for attr in node.attribute if attr.name == "to")


# com.microsoft names its quantized kernels Q<Name> (QEmbedLayerNorm, QOrderedLayerNorm) or with
# Quant/Integer/NBits; any such contrib op is treated as quantized even if it is not listed.
CONTRIB_QUANTIZED_NAME = re.compile(r"^Q[A-Z]|Quant|Integer|NBits")


def is_quantization_op(node):
    if not is_standard(node, QUANTIZATION_DOMAINS):
        return False
    if node.op_type in QUANTIZATION_OPS or node.op_type.startswith("QLinear"):
        return True
    return node.domain == "com.microsoft" and bool(CONTRIB_QUANTIZED_NAME.search(node.op_type))


def quantization_ops(model):
    for nodes in all_node_lists(model):
        yield from (node.op_type for node in nodes if is_quantization_op(node))


# Ops a dequantized weight passes through on its way to compute (scale, shift, reshape).
DEQUANT_PATH_OPS = {
    "Cast", "Sub", "Mul", "Div", "Add", "Reshape", "Transpose", "Unsqueeze", "Squeeze", "Flatten",
    "Expand", "Identity",
}
WEIGHT_CONSUMERS = {"MatMul", "Gemm", "Conv", "ConvTranspose", "Einsum", "Gather"}
KNOWN_DOMAINS = QUANTIZATION_DOMAINS | {"ai.onnx.ml"}


class ScopeIndex:
    """Consumer edges and low-bit sources keyed by (scope, name).

    Each input resolves to the innermost enclosing graph that defines the name, so a subgraph's
    local tensor never borrows the edges of a same-named outer value, while a value the subgraph
    really captures from an outer If/Loop/Scan scope keeps its edge across the boundary. Local
    functions are inlined before this runs.
    """

    def __init__(self, model):
        self.consumers = {}
        self.sources = []
        self._next_scope = 0
        self._walk(model.graph, ())

    def _walk(self, graph, chain):
        scope = self._next_scope
        self._next_scope += 1
        chain = chain + ((scope, defined_names(graph)),)
        self.sources.extend(((scope, name), data_type) for name, data_type in low_bit_values(graph))
        for node in graph.node:
            for slot, name in enumerate(node.input):
                self._add_edge((owning_scope(chain, name), name), scope, node, slot)
            for sub in node_subgraphs(node):
                self._bind_subgraph(node, sub, chain, scope)
        return scope, chain

    def _add_edge(self, key, scope, node, slot=0):
        self.consumers.setdefault(key, []).append((scope, node, slot))

    def _bind_subgraph(self, node, sub, chain, scope):
        # Values also cross a control-flow boundary through the subgraph's formal inputs and
        # outputs: Loop/Scan operands become body inputs, and branch/body outputs become the
        # parent node's outputs. Each binding is an Identity edge in the index.
        sub_scope, sub_chain = self._walk(sub, chain)
        for outer, inner in subgraph_input_bindings(node, sub):
            self._add_edge((owning_scope(chain, outer), outer), sub_scope, binding(inner))
        # A branch may return an outer-scope value directly, so resolve it through the chain.
        for inner, outer in subgraph_output_bindings(node, sub):
            self._add_edge((owning_scope(sub_chain, inner), inner), scope, binding(outer))


def binding(output_name):
    return onnx.helper.make_node("Identity", ["binding"], [output_name])


def subgraph_input_bindings(node, sub):
    # Loop: (M, cond, v...) -> (iter, cond, v...); Scan: operands map to body inputs in order.
    formal = [info.name for info in sub.input]
    if is_standard(node) and node.op_type == "Loop":
        return [(outer, inner) for outer, inner in zip(node.input[1:], formal[1:]) if outer]
    if is_standard(node) and node.op_type == "Scan":
        return [(outer, inner) for outer, inner in zip(node.input, formal) if outer]
    return []


def subgraph_output_bindings(node, sub):
    # A Loop body also returns the continue condition first; If and Scan outputs map in order.
    outputs = [info.name for info in sub.output]
    if is_standard(node) and node.op_type == "Loop":
        outputs = outputs[1:]
    return [(inner, outer) for inner, outer in zip(outputs, node.output) if outer]


def low_bit_values(graph):
    # Low-bit data can enter as a tensor (initializer, sparse value, Constant), as a graph
    # input, or be produced by a Cast to a low-bit integer type (fake quantization).
    yield from ((name, tensor.data_type) for name, tensor in named_tensors(graph)
                if tensor.data_type in QUANTIZED_WEIGHT_TYPES)
    for info in graph.input:
        yield from ((info.name, t) for t in type_elements(info.type) if t in QUANTIZED_WEIGHT_TYPES)
    for node in graph.node:
        if is_standard(node) and node.op_type == "Cast":
            yield from ((node.output[0], t) for t in cast_targets([node]) if t in QUANTIZED_WEIGHT_TYPES)


def named_tensors(graph):
    yield from ((tensor.name, tensor) for tensor in graph.initializer)
    yield from ((sparse.values.name, sparse.values) for sparse in graph.sparse_initializer)
    for node in graph.node:
        if is_standard(node) and node.op_type == "Constant":
            yield from ((node.output[0], tensor) for tensor in constant_tensors(node))


def constant_tensors(node):
    for attr in node.attribute:
        if attr.type == ATTR.TENSOR:
            yield attr.t
        elif attr.type == ATTR.SPARSE_TENSOR:
            yield attr.sparse_tensor.values


def defined_names(graph):
    names = {info.name for info in graph.input}
    names.update(tensor.name for tensor in graph.initializer)
    names.update(sparse.values.name for sparse in graph.sparse_initializer)
    names.update(output for node in graph.node for output in node.output)
    return names


def owning_scope(chain, name):
    return next((scope for scope, names in reversed(chain) if name in names), None)


def node_subgraphs(node):
    for attr in node.attribute:
        yield from ([attr.g] if attr.type == ATTR.GRAPH else list(attr.graphs))


# The input slots that carry parameters: Conv/ConvTranspose filter and bias (not the data
# input), Gemm's A/B/C, Gather's table (not the indices), either MatMul operand, and every
# Einsum operand (None = any slot).
WEIGHT_SLOTS = {
    "Conv": {1, 2}, "ConvTranspose": {1, 2}, "Gemm": {0, 1, 2}, "Gather": {0}, "MatMul": {0, 1},
    "Einsum": None,
}


def is_weight_slot(node, slot):
    if node.op_type not in WEIGHT_CONSUMERS:
        return False
    slots = WEIGHT_SLOTS.get(node.op_type)
    return slots is None or slot in slots


SHAPE_OPERAND_OPS = {"Reshape", "Expand", "Unsqueeze", "Squeeze"}


def forwards_weight_data(node, slot):
    # Shape and axes inputs do not become weight values.
    return node.op_type in DEQUANT_PATH_OPS and (slot == 0 or node.op_type not in SHAPE_OPERAND_OPS)


def standard_consumer_edges(consumers):
    for key, edges in consumers.items():
        yield from ((key, scope, node, slot) for scope, node, slot in edges if is_standard(node))


def forwarding_edges(consumers):
    for key, scope, node, slot in standard_consumer_edges(consumers):
        if forwards_weight_data(node, slot):
            yield from ((key, (scope, output)) for output in filter(None, node.output))


def weight_predecessors(consumers):
    # Traverse backwards once from actual weight slots. This handles arbitrary forwarding
    # length without repeatedly exploring shared paths from each low-bit tensor.
    seeds = {key for key, _, node, slot in standard_consumer_edges(consumers) if is_weight_slot(node, slot)}
    predecessors = {}
    for source, destination in forwarding_edges(consumers):
        predecessors.setdefault(destination, set()).add(source)
    return seeds, predecessors



def reachable_weight_values(consumers):
    visited, predecessors = weight_predecessors(consumers)
    pending = list(visited)
    while pending:
        for predecessor in predecessors.get(pending.pop(), ()):
            if predecessor not in visited:
                visited.add(predecessor)
                pending.append(predecessor)
    return visited


def quantized_weights(model):
    index = ScopeIndex(model)
    if not index.sources:
        return
    weight_values = reachable_weight_values(index.consumers)
    for key, data_type in index.sources:
        if key in weight_values:
            yield QUANTIZED_WEIGHT_TYPES[data_type]



def unverified_ops(model):
    # An operator outside the ONNX, ML and com.microsoft domains has no definition to inspect
    # once local functions are inlined, so its precision is unknown: fail closed.
    for graph in all_graphs(model.graph):
        for node in graph.node:
            if node.domain not in KNOWN_DOMAINS:
                yield f"{node.domain}:{node.op_type}"


def has_known_types(type_proto):
    # UNDEFINED (0) is no type at all, so it never proves a value's precision.
    elements = list(type_elements(type_proto))
    return bool(elements) and TENSOR.UNDEFINED not in elements


def typed_names(graph):
    # A ValueInfo counts only when it actually carries an element type.
    typed = {info.name for info in graph_value_infos(graph) if has_known_types(info.type)}
    typed.update(tensor.name for tensor in graph.initializer)
    typed.update(sparse.values.name for sparse in graph.sparse_initializer)
    return typed


def untyped_values(model):
    # After inference every graph input and node output in the main graph and its subgraphs
    # should carry a type; anything left unknown cannot be proven fp32.
    for graph in all_graphs(model.graph):
        typed = typed_names(graph)
        produced = [info.name for info in graph.input]
        produced.extend(name for node in graph.node for name in node.output)
        yield from (name for name in produced if name and name not in typed)


def inline_functions(model):
    try:
        return onnx.inliner.inline_local_functions(model)
    except Exception as error:  # noqa: BLE001 - without inlining, function bodies stay unproven
        print(f"function-inlining-failed:{type(error).__name__}")
        return model


def infer(model):
    try:
        return onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=False)
    except Exception as error:  # noqa: BLE001 - any inference failure means "unproven"
        print(f"type-inference-failed:{type(error).__name__}")
        return model


def precision_report(model):
    model = infer(inline_functions(model))
    findings = {FLOATING_TYPES[t] for t in element_types(model) if t in FLOATING_TYPES}
    findings.update(f"quantized-weight:{name}" for name in quantized_weights(model))
    findings.update(f"quantization-op:{op}" for op in quantization_ops(model))
    findings.update(f"unverified-op:{op}" for op in unverified_ops(model))
    untyped = list(untyped_values(model))
    if untyped:
        findings.add(f"untyped-values:{len(untyped)} (first: {untyped[0]})")
    for finding in sorted(findings):
        print(finding)


graph_path = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else ""
loaded = onnx.load(graph_path, load_external_data=False)
if mode == "--rewrite":
    rewrite_locations(loaded, graph_path, sys.argv[3:])
elif mode == "--precision-report":
    precision_report(loaded)
elif mode == "--locations-json":
    print(json.dumps(external_locations(loaded)))
else:
    for location in external_locations(loaded):
        print(location)
