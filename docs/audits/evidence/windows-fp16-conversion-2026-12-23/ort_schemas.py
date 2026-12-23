"""Checker-only schemas matching ORT contrib_defs.cc at 296b0cd6."""

import onnx

SOURCE = (
    "microsoft/onnxruntime@296b0cd68f736d06d098b7e6b28eb929875fc7fc:"
    "onnxruntime/core/graph/contrib_ops/contrib_defs.cc:4349-4406"
)


def infer_simplified_layer_normalization(ctx):
    data = ctx.get_input_type(0)
    scale = ctx.get_input_type(1)
    output = onnx.TypeProto()
    if scale is not None and scale.HasField("tensor_type"):
        output.tensor_type.elem_type = scale.tensor_type.elem_type
    has_shape = data is not None and data.HasField("tensor_type") \
        and data.tensor_type.HasField("shape")
    if has_shape:
        output.tensor_type.shape.CopyFrom(data.tensor_type.shape)
        rank = len(data.tensor_type.shape.dim)
        attribute = ctx.get_attribute("axis")
        axis = attribute.i if attribute else -1
        if axis < -rank or axis >= rank:
            raise ValueError("SimplifiedLayerNormalization axis is outside the input rank.")
    ctx.set_output_type(0, output)
    if ctx.get_num_outputs() < 2:
        return
    saved = onnx.TypeProto()
    stash = ctx.get_attribute("stash_type")
    saved.tensor_type.elem_type = stash.i if stash else onnx.TensorProto.FLOAT
    if saved.tensor_type.elem_type not in (onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE):
        raise ValueError("SimplifiedLayerNormalization stash_type must be FLOAT or DOUBLE.")
    if has_shape:
        saved.tensor_type.shape.CopyFrom(data.tensor_type.shape)
        saved.tensor_type.shape.dim[axis % rank].dim_value = 1
    ctx.set_output_type(1, saved)


def register():
    schema_type = onnx.defs.OpSchema
    if onnx.defs.has("SimplifiedLayerNormalization", 1, ""):
        return
    parameter = schema_type.FormalParameter
    floating = ["tensor(float16)", "tensor(float)", "tensor(double)", "tensor(bfloat16)"]
    schema = schema_type(
        "SimplifiedLayerNormalization", "", 1,
        "ORT experimental RMS normalization; checker schema from " + SOURCE,
        inputs=[parameter("X", "T"), parameter("scale", "V")],
        outputs=[
            parameter("Y", "V"),
            parameter("inv_std_var", "U",
                      param_option=schema_type.FormalParameterOption.Optional),
        ],
        type_constraints=[
            ("T", floating, "Input floating type."),
            ("V", floating, "Scale and output floating type."),
            ("U", ["tensor(float)", "tensor(double)"], "Saved statistics type."),
        ],
        attributes=[
            schema_type.Attribute("axis", onnx.helper.make_attribute("axis", -1)),
            schema_type.Attribute("epsilon", onnx.helper.make_attribute("epsilon", 1e-5)),
            schema_type.Attribute(
                "stash_type", onnx.helper.make_attribute("stash_type", onnx.TensorProto.FLOAT)),
        ],
    )
    schema.set_type_and_shape_inference_function(infer_simplified_layer_normalization)
    onnx.defs.register_schema(schema)
