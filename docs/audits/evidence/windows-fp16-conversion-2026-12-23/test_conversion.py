import pathlib
import tempfile
import unittest
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from onnx.reference import ReferenceEvaluator
import convert
import repair_qwen_vocoder


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="td-fp16-test-")
        self.previous = convert.ROOT, convert.DEST
        convert.ROOT = pathlib.Path(self.temp.name) / "source"
        convert.DEST = pathlib.Path(self.temp.name) / "dest"
        convert.ROOT.mkdir()
        convert.DEST.mkdir()

    def tearDown(self):
        convert.ROOT, convert.DEST = self.previous
        self.temp.cleanup()

    def save(self, model):
        path = convert.ROOT / "model.onnx"
        onnx.save_model(model, path, save_as_external_data=True,
                        all_tensors_to_one_file=True, location="original.data",
                        size_threshold=0, convert_attribute=True)
        return path

    def test_chunked_external_weights_and_integer_bytes(self):
        weight = np.full((1024, 2049), 0.125, dtype=np.float32)
        packed = np.array([0, 17, 255, 129], dtype=np.uint8)
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])], "external",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1024])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2049])],
            [numpy_helper.from_array(weight, "w"), numpy_helper.from_array(packed, "packed")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        self.save(model)
        result = convert.convert("model.onnx")
        self.assertEqual("converted-and-checked", result["status"])
        converted = onnx.load(convert.DEST / "model.onnx")
        tensors = {tensor.name: numpy_helper.to_array(tensor) for tensor in converted.graph.initializer}
        np.testing.assert_array_equal(tensors["packed"], packed)
        self.assertEqual(np.float16, tensors["w"].dtype)
        feed = {"x": np.ones((1, 1024), dtype=np.float32)}
        output = ReferenceEvaluator(converted).run(None, feed)[0]
        np.testing.assert_array_equal(output, feed["x"] @ weight)

    def test_control_flow_keeps_float32_io(self):
        def branch(name):
            return helper.make_graph(
                [helper.make_node("Identity", ["x"], [name])], name, [],
                [helper.make_tensor_value_info(name, TensorProto.FLOAT, [2])])
        graph = helper.make_graph(
            [helper.make_node("If", ["condition"], ["y"],
                              then_branch=branch("then_y"), else_branch=branch("else_y"))],
            "conditional", [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [2]),
                helper.make_tensor_value_info("condition", TensorProto.BOOL, [])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])])
        self.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9))
        convert.convert("model.onnx")
        model = onnx.load(convert.DEST / "model.onnx")
        for condition in [True, False]:
            feed = {"x": np.array([1.25, -2.5], dtype=np.float32),
                    "condition": np.array(condition)}
            np.testing.assert_array_equal(ReferenceEvaluator(model).run(None, feed)[0], feed["x"])

    def test_mixed_existing_half_model(self):
        graph = helper.make_graph([
            helper.make_node("Cast", ["x"], ["xh"], to=TensorProto.FLOAT16),
            helper.make_node("Add", ["xh", "half_weight"], ["sumh"]),
            helper.make_node("Cast", ["sumh"], ["sumf"], to=TensorProto.FLOAT),
            helper.make_node("Add", ["sumf", "float_weight"], ["y"])],
            "mixed", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
            [numpy_helper.from_array(np.array([1, 2], dtype=np.float16), "half_weight"),
             numpy_helper.from_array(np.array([3, 4], dtype=np.float32), "float_weight")])
        self.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9))
        convert.convert("model.onnx")
        model = onnx.load(convert.DEST / "model.onnx")
        feed = {"x": np.array([1, 1], dtype=np.float32)}
        np.testing.assert_array_equal(ReferenceEvaluator(model).run(None, feed)[0],
                                      np.array([5, 7], dtype=np.float32))

    def test_output_also_consumed_internally(self):
        graph = helper.make_graph([
            helper.make_node("Identity", ["x"], ["hidden_states"]),
            helper.make_node("MatMul", ["hidden_states", "w"], ["logits"])],
            "shared-output", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("hidden_states", TensorProto.FLOAT, [1, 2]),
             helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])],
            [numpy_helper.from_array(np.eye(2, dtype=np.float32), "w")])
        self.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9))
        convert.convert("model.onnx")
        model = onnx.load(convert.DEST / "model.onnx")
        feed = {"x": np.array([[1.25, -2.5]], dtype=np.float32)}
        for output in ReferenceEvaluator(model).run(None, feed):
            np.testing.assert_array_equal(output, feed["x"])

    def normalization_model(self, scale_type=TensorProto.FLOAT):
        graph = helper.make_graph(
            [helper.make_node("SimplifiedLayerNormalization", ["x", "scale"],
                              ["y", "saved"], axis=-1, epsilon=1e-5, stash_type=TensorProto.FLOAT)],
            "ort-rms-norm",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3]),
             helper.make_tensor_value_info("scale", scale_type, [3])],
            [helper.make_tensor_value_info("y", scale_type, [2, 3]),
             helper.make_tensor_value_info("saved", TensorProto.FLOAT, [2, 1])])
        return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)

    def test_ort_normalization_schema_and_conversion(self):
        source = self.normalization_model()
        source.graph.input.pop()
        source.graph.initializer.append(numpy_helper.from_array(np.ones(3, dtype=np.float32), "scale"))
        self.save(source)
        result = convert.convert("model.onnx")
        self.assertTrue(result["checkerFullCheck"])
        model = onnx.load(convert.DEST / "model.onnx")
        onnx.checker.check_model(model, full_check=True)
        inferred = onnx.shape_inference.infer_shapes(self.normalization_model(), strict_mode=True)
        self.assertEqual([2, 1], [d.dim_value for d in inferred.graph.output[1].type.tensor_type.shape.dim])

    def test_ort_normalization_rejects_invalid_scale(self):
        with self.assertRaises(Exception):
            onnx.checker.check_model(self.normalization_model(TensorProto.INT32), full_check=True)

    def test_ort_normalization_single_output_converts_to_half(self):
        source = self.normalization_model()
        source.graph.input.pop()
        source.graph.output.pop()
        source.graph.node[0].output.pop()
        source.graph.initializer.append(numpy_helper.from_array(np.ones(3, dtype=np.float32), "scale"))
        self.save(source)
        convert.convert("model.onnx")
        model = onnx.load(convert.DEST / "model.onnx")
        scale = next(t for t in model.graph.initializer if t.name == "scale")
        self.assertEqual(TensorProto.FLOAT16, scale.data_type)
        onnx.checker.check_model(model, full_check=True)

    def test_ort_normalization_rejects_invalid_attribute(self):
        model = self.normalization_model()
        for attribute in model.graph.node[0].attribute:
            if attribute.name == "epsilon":
                attribute.CopyFrom(helper.make_attribute("epsilon", "wrong"))
        with self.assertRaises(onnx.checker.ValidationError):
            onnx.checker.check_model(model, full_check=True)

    def test_ort_normalization_rejects_inconsistent_output(self):
        model = self.normalization_model()
        model.graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT16
        with self.assertRaises(onnx.shape_inference.InferenceError):
            onnx.checker.check_model(model, full_check=True)

    def test_ort_normalization_rejects_invalid_axis(self):
        model = self.normalization_model()
        model.graph.node[0].attribute[0].i = 4
        with self.assertRaises(Exception):
            onnx.checker.check_model(model, full_check=True)

    def test_decomposed_layer_norm_survives_large_activations(self):
        nodes = [helper.make_node("ReduceMean", ["x"], ["mean"], axes=[-1]),
                 helper.make_node("Sub", ["x", "mean"], ["centered"]),
                 helper.make_node("Pow", ["centered", "two"], ["squared"]),
                 helper.make_node("ReduceMean", ["squared"], ["variance"], axes=[-1]),
                 helper.make_node("Add", ["variance", "epsilon"], ["stable"]),
                 helper.make_node("Sqrt", ["stable"], ["deviation"]),
                 helper.make_node("Div", ["centered", "deviation"], ["y"])]
        for index, node in enumerate(nodes):
            node.name = f"norm_{index}"
        shape = [1, 512]
        graph = helper.make_graph(
            nodes, "layer_norm",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
            [numpy_helper.from_array(np.array(2, np.float32), "two"),
             numpy_helper.from_array(np.array(1e-5, np.float32), "epsilon")])
        source = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        path = self.save(source)
        convert.convert("model.onnx")
        values = np.random.default_rng(0).normal(size=shape).astype(np.float32)
        values[0, 7] = 503
        expected = ReferenceEvaluator(onnx.load(path)).run(None, {"x": values})[0]
        actual = ReferenceEvaluator(onnx.load(convert.DEST / "model.onnx")).run(None, {"x": values})[0]
        np.testing.assert_allclose(actual, expected, atol=0.02)

    def test_vocoder_repair_restores_rotary_frequencies(self):
        name = repair_qwen_vocoder.CONSTANT
        garbage = np.zeros((1, 32, 1), np.float32)
        garbage[0, 0, 0] = -1.8e24
        node = helper.make_node("Constant", [], [name], value=numpy_helper.from_array(garbage, name))
        output = helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 32, 1])
        model = helper.make_model(helper.make_graph([node], "rotary", [], [output]),
                                  opset_imports=[helper.make_opsetid("", 17)])
        np.testing.assert_array_equal(ReferenceEvaluator(model).run(None, {})[0], garbage)
        repair_qwen_vocoder.repair(model)
        actual = ReferenceEvaluator(model).run(None, {})[0].ravel()
        self.assertEqual(actual[0], 1)
        np.testing.assert_allclose(actual[1:] / actual[:-1], 10000 ** (-1 / 32), rtol=1e-5)
        with self.assertRaisesRegex(ValueError, "already correct"):
            repair_qwen_vocoder.repair(model)
        with self.assertRaisesRegex(ValueError, "Expected one"):
            repair_qwen_vocoder.repair(model, "missing")



if __name__ == "__main__":
    unittest.main()
